"""Tests for event replay and plan-vs-actual reconciliation."""
import json
import tempfile
import unittest
from pathlib import Path

import _bootstrap  # noqa: F401
from retire_tool.journal import EventJournal, read_journal, write_journal
from retire_tool.model import load_fleet
from retire_tool.planner import plan_retirement
from retire_tool.replay import reconcile, replay_events
from retire_tool.scenario import (
    ScenarioConfig,
    build_demo_scenario,
    load_scenario,
    replay_from_files,
    run_scenario,
)
from retire_tool.runtime import Orchestrator, RunConfig


class CanonicalDrillReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fleet = load_fleet(_bootstrap.FLEET_JSON)
        cls.scenario = load_scenario(_bootstrap.SCENARIO_JSON)
        cls.plan = plan_retirement(cls.fleet)
        cls.result = run_scenario(cls.fleet, cls.scenario,
                                  out_dir=Path(tempfile.mkdtemp(prefix="retire-test-")))
        cls.report = cls.result.report

    def test_canonical_narrative_outcome(self):
        r = self.report
        self.assertEqual(r.verdict, "SAFE_DEVIATION")
        self.assertEqual(r.planned_order, [
            "inst-beta-old", "inst-gamma-vision", "inst-echo-c", "inst-delta-long"])
        # Faults reorder actual commits: fast gamma/delta first, echo's late ack
        # at ~21.7s, beta only after its 26s partition heals at 28.1s.
        self.assertEqual(r.actual_commit_order, [
            "inst-gamma-vision", "inst-delta-long", "inst-echo-c", "inst-beta-old"])
        self.assertEqual(r.final_retired, [
            "inst-beta-old", "inst-gamma-vision", "inst-delta-long"])
        self.assertEqual(r.rolled_back, ["inst-echo-c"])
        self.assertEqual(r.held_unresolved, [])
        self.assertFalse(r.order_match)

    def test_anomaly_ledger_counts(self):
        led = self.report.anomaly_ledger
        self.assertEqual(len(led["disconnects"]), 2)
        self.assertEqual(led["open_disconnects"], [])
        windows = {d["instance_id"]: d for d in led["disconnects"]}
        self.assertAlmostEqual(windows["inst-beta-old"]["duration_s"], 26.0, delta=0.2)
        self.assertAlmostEqual(windows["inst-alpha-a"]["duration_s"], 14.0, delta=0.2)
        missing_iids = {m["instance_id"] for m in led["missing_results"]}
        self.assertEqual(missing_iids, {"inst-beta-old", "inst-echo-c"})
        self.assertEqual(len(led["rollbacks"]), 1)
        self.assertEqual(led["rollbacks"][0]["instance_id"], "inst-echo-c")
        self.assertAlmostEqual(led["total_rollback_cold_cost_s"], 0.3, places=3)
        self.assertEqual(led["rejected_count"], 0)
        self.assertEqual(led["unfinished_count"], 0)
        self.assertEqual(led["request_counts"].get("delivered"),
                         sum(led["request_counts"].values()))
        # Distinct late-report vs genuinely-slow accounting.
        self.assertGreater(led["slow_result_count"], 0)
        self.assertGreaterEqual(led["late_slow_result_count"], 5)  # 5 pinned slows
        self.assertEqual(led["late_report_count"],
                         led["late_stats_count"] + led["late_result_count"])

    def test_load_distribution_matches_original(self):
        rows = {r["input_type"]: r for r in self.report.load_diff["by_type"]}
        self.assertEqual(set(rows), {"short_text", "long_text", "vision"})
        for t, row in rows.items():
            # Seeded Poisson load over 60s stays within ~10% of the demand rate.
            self.assertGreater(row["rate_ratio"], 0.85)
            self.assertLess(row["rate_ratio"], 1.15)
            self.assertLess(abs(row["mix_delta_pp"]), 2.0)
        # Per-instance share rows exist for every plan capacity entry.
        self.assertGreater(len(self.report.load_diff["instance_shares"]), 10)

    def test_capacity_trace_ends_green_after_recovery(self):
        trace = self.report.capacity_comparison
        self.assertGreaterEqual(len(trace), 10)
        self.assertTrue(trace[-1]["ok"])
        failing = [row for row in trace if not row["ok"]]
        self.assertEqual(len(failing), 1)
        self.assertIn("disconnect:inst-alpha-a", failing[0]["trigger"])
        self.assertTrue(self.report.safety["breach_count"] >= 1)
        self.assertTrue(self.report.safety["resolved_breaches"])

    def test_markdown_report_contains_all_sections(self):
        md = self.report.render_markdown()
        for heading in ("下线次序核对", "原始请求分布 vs 实际负载", "容量轨迹",
                       "故障与迟到台账", "建议"):
            self.assertIn(heading, md)
        self.assertIn("SAFE_DEVIATION", md)
        self.assertIn("inst-echo-c", md)

    def test_artifacts_written_and_replay_from_files(self):
        out = self.result.out_dir
        for name in ("plan.json", "reconciliation.json", "reconciliation.md",
                     "events.jsonl", "scenario.json"):
            self.assertTrue((out / name).exists(), msg=name)
        report2 = replay_from_files(out / "events.jsonl", out / "plan.json")
        self.assertEqual(report2.verdict, self.report.verdict)
        self.assertEqual(report2.actual_commit_order, self.report.actual_commit_order)
        # The JSON report is serializable and carries the full diff.
        payload = json.loads(json.dumps(self.report.to_dict(), ensure_ascii=False))
        self.assertEqual(payload["verdict"], "SAFE_DEVIATION")


class JournalRoundTripTests(unittest.TestCase):
    def test_journal_jsonl_roundtrip_and_fold(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            journal = EventJournal(path)
            journal.append("RUN_START", 0.0, plan_id="p1")
            journal.append("STEP_COMMITTED", 1.5, instance_id="i1")
            journal.close()
            events = read_journal(path)
            self.assertEqual([e.type for e in events], ["RUN_START", "STEP_COMMITTED"])
            # A reopened journal continues sequence numbers.
            journal2 = EventJournal(path)
            journal2.append("RUN_END", 2.0)
            journal2.close()
            events2 = read_journal(path)
            self.assertEqual([e.seq for e in events2], [1, 2, 3])
            state = replay_events(events2)
            self.assertIsNotNone(state["run_start"])
            self.assertEqual(state["commits"][0]["instance_id"], "i1")

    def test_write_journal_helper(self):
        events = [EventJournal().append("X", 1.0, a=1)]
        with tempfile.TemporaryDirectory() as tmp:
            path = write_journal(Path(tmp) / "e.jsonl", events)
            self.assertEqual(len(read_journal(path)), 1)


class DeterminismTests(unittest.TestCase):
    def test_two_runs_produce_identical_event_streams(self):
        fleet = load_fleet(_bootstrap.FLEET_JSON)
        scenario = ScenarioConfig.from_dict(build_demo_scenario())
        plan = plan_retirement(fleet)

        def run():
            journal = EventJournal()
            orch = Orchestrator(plan, fleet.instances, journal,
                                config=scenario.run, faults=scenario.faults)
            orch.run()
            return [(e.seq, e.ts, e.type, e.payload) for e in journal.events]

        a = run()
        b = run()
        self.assertEqual(len(a), len(b))
        for ea, eb in zip(a, b):
            self.assertEqual(ea, eb)


class ScenarioSchemaTests(unittest.TestCase):
    def test_shipped_scenario_matches_builder(self):
        shipped = load_scenario(_bootstrap.SCENARIO_JSON).to_dict()
        built = build_demo_scenario()
        self.assertEqual(shipped["faults"], built["faults"])
        self.assertEqual(shipped["seed"], 20261203)
        self.assertEqual(built["seed"], 20261203)
        # The loader injects the top-level seed into the RunConfig as well.
        self.assertEqual(shipped["run"]["seed"], 20261203)
        rebuilt_run = ScenarioConfig.from_dict(built).to_dict()["run"]
        self.assertEqual(shipped["run"], rebuilt_run)

    def test_scenario_from_dict_validation(self):
        with self.assertRaises(ValueError):
            ScenarioConfig.from_dict({"faults": "not-a-list"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
