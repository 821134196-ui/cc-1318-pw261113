"""Tests for the fault-tolerant draining orchestrator.

These run small deterministic discrete-event simulations entirely in-process with
in-memory journals, exercising the three required failure modes:

* process disconnect / partition with outbox buffering and reconnect flush;
* late reports (delayed drain acknowledgement + pinned slow requests);
* missing results -> reversible held checkpoint;
* survivor disconnect breaking the vector constraint -> LIFO rollback with the
  instance's measured cold-start cost and a restored feasible fleet.
"""
import unittest

import _bootstrap  # noqa: F401
from retire_tool.journal import (
    EventJournal,
    EV_STEP_COMMITTED,
    EV_STEP_HELD,
    EV_STEP_ROLLED_BACK,
    EV_COLD_START,
    EV_BREACH_DETECTED,
    EV_DISCONNECT,
    EV_RECONNECT,
    EV_DRAIN_ACK,
)
from retire_tool.model import ColdStartStats, FleetSpec, InstanceStats, ThroughputStat, TrafficProfile
from retire_tool.planner import plan_retirement
from retire_tool.replay import reconcile
from retire_tool.runtime import Orchestrator, RunConfig


def inst(iid, caps, *, cold_count=10, cold_total=1.0, cold_last=0.1,
         age_days=0.0, role=None, version="2.4.1", variant="stable"):
    throughput = {}
    for t, rps in caps.items():
        throughput[t] = ThroughputStat(
            input_type=t, rps=float(rps), samples=100,
            mean_latency_s=(1.0 / rps if rps > 0 else 0.0),
            p95_latency_s=(1.2 / rps if rps > 0 else 0.0), confidence=1.0)
    return InstanceStats(instance_id=iid, model="tiny-infer", version=version,
                         age_days=age_days, role=role, tags={"variant": variant},
                         cold_start=ColdStartStats(count=cold_count, total_seconds=cold_total,
                                                   last_seconds=cold_last),
                         throughput=throughput)


def fleet(instances, rates, tu=0.75):
    return FleetSpec(traffic=TrafficProfile(rates_override=dict(rates)),
                     instances=instances,
                     options={"target_utilization": tu, "ordering": "ops"})


def run_sim(fleet_obj, plan, faults, cfg_kwargs, seed=101):
    cfg = RunConfig(seed=seed, **cfg_kwargs)
    journal = EventJournal()
    orch = Orchestrator(plan, fleet_obj.instances, journal, config=cfg, faults=faults)
    orch.run()
    report = reconcile(plan, journal.events, late_threshold_s=cfg.late_threshold_s)
    return orch, journal, report


def types(journal, event_type):
    return journal.by_type(event_type)


class DisconnectHoldReconnectTests(unittest.TestCase):
    def setUp(self):
        self.fleet = fleet([
            inst("inst-anchor", {"short_text": 20.0}, role="anchor"),
            inst("inst-retire", {"short_text": 20.0}, cold_count=200, cold_total=96.0,
                 cold_last=0.48, age_days=540, role="disconnect_target",
                 version="1.9.0", variant="legacy"),
        ], {"short_text": 4.0})
        self.plan = plan_retirement(self.fleet)
        self.assertEqual(self.plan.order, ["inst-retire"])

    def test_disconnect_during_drain_holds_then_commits_after_reconnect(self):
        faults = [{
            "kind": "disconnect", "target": "role:disconnect_target",
            "trigger": "step_drain_started", "delay_s": 0.05, "duration_s": 4.0,
            "pin_slow": {"count": 1, "type": "short_text", "multiplier": [30.0, 50.0]},
            "reason": "test partition",
        }]
        orch, journal, report = run_sim(self.fleet, self.plan, faults, dict(
            horizon_s=3.0, hard_stop_s=12.0, plan_start_s=0.5, step_gap_s=0.3,
            drain_timeout_s=1.0, base_report_delay_s=0.02, late_threshold_s=1.0,
            slow_fraction=0.0, stats_interval_s=1000.0))

        held = types(journal, EV_STEP_HELD)
        self.assertEqual(len(held), 1)
        self.assertEqual(held[0].payload["instance_id"], "inst-retire")
        self.assertTrue(held[0].payload["reversible"])
        missing = held[0].payload["reason"]
        self.assertIn("inflight_results", missing)
        self.assertIn("connectivity", missing)

        discs = types(journal, EV_DISCONNECT)
        recs = types(journal, EV_RECONNECT)
        self.assertEqual(len(discs), 1)
        self.assertTrue(discs[0].payload["applied"])
        self.assertEqual(len(recs), 1)
        self.assertAlmostEqual(recs[0].ts - discs[0].ts, 4.0, places=2)
        # Buffered messages were flushed at reconnect.
        self.assertGreaterEqual(recs[0].payload["flushed_messages"], 1)

        commits = types(journal, EV_STEP_COMMITTED)
        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[0].payload["instance_id"], "inst-retire")
        self.assertGreaterEqual(commits[0].ts, recs[0].ts - 1e-6)

        # The pinned slow request really executed and its completion is recorded.
        pins = [e for e in journal.by_type("REQUEST_COMPLETED")
                if str(e.payload.get("request_id", "")).startswith("pin-slow-")]
        self.assertEqual(len(pins), 1)
        self.assertTrue(pins[0].payload["pinned"])
        self.assertTrue(pins[0].payload["slow"])
        self.assertGreater(pins[0].payload["duration_s"], 1.0)

        end = journal.by_type("RUN_END")[0].payload
        self.assertEqual(end["final_states"]["inst-retire"], "retired")
        self.assertEqual(end["unfinished_count"], 0)
        self.assertEqual(report.verdict, "SAFE_DEVIATION")
        self.assertEqual(report.actual_commit_order, ["inst-retire"])
        self.assertEqual(report.held_unresolved, [])
        self.assertEqual(report.rolled_back, [])


class LateReportTests(unittest.TestCase):
    def setUp(self):
        self.fleet = fleet([
            inst("inst-anchor", {"short_text": 20.0}, role="anchor"),
            inst("inst-late", {"short_text": 20.0}, cold_count=30, cold_total=9.0,
                 cold_last=0.3, age_days=150, role="late_reporter"),
        ], {"short_text": 4.0})
        self.plan = plan_retirement(self.fleet)
        self.assertEqual(self.plan.order, ["inst-late"])

    def test_late_ack_and_slow_result_keep_step_held_until_arrival(self):
        faults = [{
            "kind": "late_reports", "target": "role:late_reporter",
            "trigger": "step_drain_started", "delay_s": 2.0,
            "pin_slow": {"count": 1, "type": "short_text", "multiplier": [60.0, 120.0]},
            "reason": "test late reports",
        }]
        orch, journal, report = run_sim(self.fleet, self.plan, faults, dict(
            horizon_s=3.0, hard_stop_s=12.0, plan_start_s=0.5, step_gap_s=0.3,
            drain_timeout_s=0.8, base_report_delay_s=0.02, late_threshold_s=1.0,
            slow_fraction=0.0, stats_interval_s=1000.0))

        held = types(journal, EV_STEP_HELD)
        self.assertEqual(len(held), 1)
        self.assertIn("inflight_results", held[0].payload["reason"])

        acks = types(journal, EV_DRAIN_ACK)
        self.assertEqual(len(acks), 1)
        # Ack transport lag = base 0.02 + injected 2.0s.
        self.assertAlmostEqual(acks[0].payload["lag_s"], 2.02, delta=0.05)

        commits = types(journal, EV_STEP_COMMITTED)
        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[0].payload["instance_id"], "inst-late")
        # Commit can only happen after the late ack was received.
        self.assertGreaterEqual(commits[0].ts, acks[0].ts - 1e-6)

        ledger = report.anomaly_ledger
        self.assertGreaterEqual(ledger["late_result_count"], 1)
        self.assertGreaterEqual(ledger["late_slow_result_count"], 1)
        self.assertEqual(ledger["disconnects"], [])
        self.assertEqual(report.verdict, "SAFE_DEVIATION")


class LifoRollbackTests(unittest.TestCase):
    def setUp(self):
        # Demand 10 rps @ .75 -> required 13.33. Anchors A+B = 16 cover; each
        # anchor alone (8) and the retirement target C (10) do not, so the exact
        # planner retires exactly C. Rolling C back restores {B+C}=18.
        self.fleet = fleet([
            inst("inst-anchor-a", {"short_text": 8.0}, cold_count=40, cold_total=12.0,
                 cold_last=0.3, role="survivor_anchor"),
            inst("inst-anchor-b", {"short_text": 8.0}, cold_count=40, cold_total=11.2,
                 cold_last=0.28, role="survivor_backup"),
            inst("inst-old-c", {"short_text": 10.0}, cold_count=200, cold_total=96.0,
                 cold_last=0.48, age_days=540, role="retire_target",
                 version="1.9.0", variant="legacy"),
        ], {"short_text": 10.0})
        self.plan = plan_retirement(self.fleet)
        self.assertEqual(self.plan.order, ["inst-old-c"])

    def test_survivor_disconnect_triggers_one_lifo_rollback_with_cold_cost(self):
        faults = [{
            "kind": "disconnect", "target": "role:survivor_anchor",
            "at_s": 2.0, "duration_s": 5.0,
            "reason": "anchor partition",
        }]
        orch, journal, report = run_sim(self.fleet, self.plan, faults, dict(
            horizon_s=4.0, hard_stop_s=14.0, plan_start_s=0.5, step_gap_s=0.3,
            drain_timeout_s=1.0, base_report_delay_s=0.02, late_threshold_s=1.0,
            slow_fraction=0.0, stats_interval_s=1000.0), seed=202)

        commits = types(journal, EV_STEP_COMMITTED)
        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[0].payload["instance_id"], "inst-old-c")
        self.assertLess(commits[0].ts, 2.0)

        breaches = types(journal, EV_BREACH_DETECTED)
        self.assertGreaterEqual(len(breaches), 1)
        self.assertEqual(breaches[-1].payload["action"], "lifo-rollback")

        rollbacks = types(journal, EV_STEP_ROLLED_BACK)
        self.assertEqual(len(rollbacks), 1)
        rb = rollbacks[0].payload
        self.assertEqual(rb["instance_id"], "inst-old-c")
        self.assertTrue(rb["was_committed"])
        self.assertAlmostEqual(rb["cold_start_cost_s"], 0.48, places=3)
        self.assertEqual(rb["reversal"], "restart-process-and-reroute")

        colds = types(journal, EV_COLD_START)
        self.assertEqual(len(colds), 1)
        self.assertAlmostEqual(colds[0].payload["cost_s"], 0.48, places=3)
        # The measured restart cost is folded into the accumulated cold history.
        self.assertAlmostEqual(colds[0].payload["accumulated_cost_s"], 96.48, places=3)

        # The after-rollback safety check is green and stays green after reconnect.
        checks = journal.by_type("SAFETY_RECHECK")
        self.assertTrue(checks[-1].payload["ok"])
        self.assertTrue(report.safety["last_check_ok"])
        self.assertTrue(report.safety["resolved_breaches"])

        end = journal.by_type("RUN_END")[0].payload
        self.assertEqual(end["final_states"]["inst-old-c"], "active")
        self.assertEqual(end["final_states"]["inst-anchor-a"], "active")
        self.assertEqual(end["unfinished_count"], 0)
        self.assertEqual(len(journal.by_type("REQUEST_REJECTED")), 0)

        # After the rollback the restored instance serves new traffic again.
        post_rollback = [e for e in journal.by_type("REQUEST_COMPLETED")
                         if e.payload.get("instance_id") == "inst-old-c" and e.ts > 2.0]
        self.assertGreater(len(post_rollback), 0)

        self.assertEqual(report.verdict, "SAFE_DEVIATION")
        self.assertEqual(report.rolled_back, ["inst-old-c"])
        self.assertEqual(report.final_retired, [])


class RoutingExclusionTests(unittest.TestCase):
    def test_draining_and_disconnected_instances_receive_no_new_requests(self):
        fleet_obj = fleet([
            inst("inst-a", {"short_text": 50.0}, role="anchor"),
            inst("inst-drain", {"short_text": 50.0}, cold_total=50.0, age_days=300,
                 role="drain_target"),
        ], {"short_text": 8.0})
        plan = plan_retirement(fleet_obj)
        self.assertEqual(plan.order, ["inst-drain"])
        faults = [{
            "kind": "disconnect", "target": "role:drain_target",
            "trigger": "step_drain_started", "delay_s": 0.01, "duration_s": 20.0,
            "pin_slow": {"count": 1, "type": "short_text", "multiplier": [60.0, 120.0]},
            "reason": "long partition",
        }]
        orch, journal, report = run_sim(fleet_obj, plan, faults, dict(
            horizon_s=5.0, hard_stop_s=12.0, plan_start_s=0.5, step_gap_s=0.3,
            drain_timeout_s=0.5, base_report_delay_s=0.02,
            slow_fraction=0.0, stats_interval_s=1000.0), seed=7)

        drain_start = journal.by_type("DRAIN_STARTED")[0].ts
        # Cordoned instance must not receive any NEW (post-cordon) request; only
        # requests that arrived before drain started can complete.
        for ev in journal.by_type("REQUEST_COMPLETED"):
            if ev.payload.get("instance_id") == "inst-drain":
                self.assertLessEqual(float(ev.payload.get("arrival_ts", 0.0)),
                                    drain_start + 1e-9)
        # No capacity rejections: the healthy anchor absorbs the whole distribution.
        self.assertEqual(len(journal.by_type("REQUEST_REJECTED")), 0)
        anchor_done = [e for e in journal.by_type("REQUEST_COMPLETED")
                       if e.payload["instance_id"] == "inst-a"]
        self.assertGreater(len(anchor_done), 0)
        # The drain target is held and its reconnect (20.5s) is beyond hard stop,
        # so the step remains a held reversible checkpoint at run end.
        held = journal.by_type(EV_STEP_HELD)
        self.assertEqual(len(held), 1)
        end = journal.by_type("RUN_END")[0].payload
        self.assertEqual(end["final_states"]["inst-drain"], "held_checkpoint")
        self.assertEqual(report.held_unresolved, ["inst-drain"])
        self.assertEqual(report.verdict, "SAFE_DEVIATION")


if __name__ == "__main__":
    unittest.main(verbosity=2)
