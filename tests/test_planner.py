"""Tests for the vector-constraint retirement planner."""
import json
import tempfile
import unittest
from pathlib import Path

import _bootstrap  # noqa: F401  (repo root on sys.path)
from retire_tool.model import (
    ColdStartStats,
    FleetSpec,
    InstanceStats,
    ThroughputStat,
    TrafficProfile,
    load_fleet,
    read_json,
    write_json,
)
from retire_tool.planner import (
    PlanOptions,
    plan_retirement,
    verify_plan,
)


def make_inst(iid, caps, *, cold_count=10, cold_total=1.0, cold_last=0.1,
              age_days=0.0, role=None, version="2.0.0", variant="stable"):
    throughput = {}
    for t, rps in caps.items():
        throughput[t] = ThroughputStat(
            input_type=t, rps=float(rps), samples=100,
            mean_latency_s=(1.0 / rps if rps > 0 else 0.0),
            p95_latency_s=(1.2 / rps if rps > 0 else 0.0), confidence=1.0)
    return InstanceStats(
        instance_id=iid, model="tiny-infer", version=version, endpoint=f"127.0.0.1:0",
        age_days=age_days, role=role, tags={"variant": variant},
        cold_start=ColdStartStats(count=cold_count, total_seconds=cold_total,
                                 last_seconds=cold_last),
        throughput=throughput)


def make_fleet(instances, rates, *, target_utilization=0.75, ordering="ops"):
    return FleetSpec(
        traffic=TrafficProfile(rates_override={t: float(r) for t, r in rates.items()}),
        instances=instances,
        options={"target_utilization": target_utilization, "ordering": ordering})


class CanonicalExampleFleetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fleet = load_fleet(_bootstrap.FLEET_JSON)
        cls.plan = plan_retirement(cls.fleet)

    def test_example_fleet_is_feasible_and_selects_four(self):
        self.assertTrue(self.plan.feasible, msg=self.plan.warnings)
        self.assertEqual(self.plan.selection, "exact-max-cardinality")
        self.assertEqual(self.plan.order, [
            "inst-beta-old", "inst-gamma-vision", "inst-echo-c", "inst-delta-long"])
        self.assertEqual(self.plan.retained, ["inst-alpha-a", "inst-alpha-b"])

    def test_scores_are_strictly_monotonic_in_order(self):
        scores = [s.score.score for s in self.plan.steps]
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[1], scores[2])
        self.assertGreater(scores[2], scores[3])
        # Every step carries its measured rollback price.
        for step in self.plan.steps:
            self.assertGreater(step.score.rollback_cold_start_s, 0.0)

    def test_every_prefix_satisfies_vector_constraint(self):
        records = verify_plan(self.fleet, self.plan.to_dict())
        self.assertEqual(len(records), len(self.plan.order))
        for rec in records:
            self.assertTrue(rec["feasible"], msg=rec)
            for check in rec["checks"]:
                self.assertGreaterEqual(check["available_rps"] + 1e-9, check["required_rps"])
                self.assertLessEqual(check["utilization"], self.fleet.options["target_utilization"] + 1e-9)

    def test_plan_json_roundtrip_verifies(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            write_json(path, self.plan.to_dict())
            loaded = read_json(path)
            records = verify_plan(self.fleet, loaded)
            self.assertTrue(all(r["feasible"] for r in records))
            self.assertEqual(loaded["order"], self.plan.order)
            # Cold-start accounting is present per instance.
            self.assertAlmostEqual(loaded["cold_start_mean_s"]["inst-beta-old"], 0.48, places=4)
            self.assertAlmostEqual(
                loaded["cold_start_accumulated_s"]["inst-beta-old"], 96.0, places=4)


class VectorConstraintTests(unittest.TestCase):
    def test_single_type_minimum_two_survivors_forced(self):
        # Demand 10 rps @ tu .75 -> required 13.33. A=8, B=8 each insufficient
        # alone, together 16 cover; C=1 is the only retireable instance.
        fleet = make_fleet([
            make_inst("A", {"short_text": 8.0}, role="anchor_a"),
            make_inst("B", {"short_text": 8.0}, role="anchor_b"),
            make_inst("C", {"short_text": 1.0}, cold_total=50.0, age_days=300,
                      role="old_c"),
        ], {"short_text": 10.0})
        plan = plan_retirement(fleet)
        self.assertTrue(plan.feasible, plan.warnings)
        self.assertEqual(plan.order, ["C"])
        self.assertEqual(set(plan.retained), {"A", "B"})

    def test_stricter_utilization_reduces_retirement_count(self):
        instances = [
            make_inst("a1", {"short_text": 40.0}),
            make_inst("a2", {"short_text": 40.0}),
            make_inst("r1", {"short_text": 30.0}, cold_total=80.0, age_days=400),
            make_inst("r2", {"short_text": 30.0}, cold_total=60.0, age_days=300),
        ]
        loose = plan_retirement(make_fleet(instances, {"short_text": 60.0},
                                          target_utilization=0.9))
        strict = plan_retirement(make_fleet(instances, {"short_text": 60.0},
                                            target_utilization=0.5))
        self.assertGreaterEqual(len(loose.order), len(strict.order))
        for plan in (loose, strict):
            records = verify_plan(make_fleet(instances, {"short_text": 60.0},
                                             target_utilization=plan.options.target_utilization),
                                  plan.to_dict())
            self.assertTrue(all(r["feasible"] for r in records))

    def test_multi_type_specialist_constraint(self):
        # vision demand can only be covered by the vision specialist plus anchors;
        # the long specialist must stay while vision is retired? Construct:
        # anchors cover short+long but not vision; v is the vision carrier.
        fleet = make_fleet([
            make_inst("anchor1", {"short_text": 50.0, "long_text": 10.0, "vision": 2.0}),
            make_inst("anchor2", {"short_text": 50.0, "long_text": 10.0, "vision": 2.0}),
            make_inst("vision", {"short_text": 10.0, "long_text": 2.0, "vision": 30.0},
                      role="vision_specialist"),
            make_inst("old", {"short_text": 20.0, "long_text": 2.0, "vision": 1.0},
                      cold_total=90.0, age_days=500),
        ], {"short_text": 60.0, "long_text": 12.0, "vision": 8.0},
            target_utilization=0.75)
        plan = plan_retirement(fleet)
        self.assertTrue(plan.feasible, plan.warnings)
        # required vision = 10.667; anchors together give 4, old gives 1 -> only
        # keeping "vision" guarantees the vector constraint.
        self.assertNotIn("vision", plan.order)
        self.assertIn("vision", plan.retained)
        records = verify_plan(fleet, plan.to_dict())
        self.assertTrue(all(r["feasible"] for r in records))

    def test_infeasible_fleet_returns_empty_plan(self):
        fleet = make_fleet([
            make_inst("tiny", {"short_text": 1.0}),
        ], {"short_text": 100.0}, target_utilization=0.75)
        plan = plan_retirement(fleet)
        self.assertFalse(plan.feasible)
        self.assertEqual(plan.order, [])
        self.assertEqual(plan.retained, ["tiny"])
        self.assertTrue(any("接不住" in w or "容量" in w for w in plan.warnings))

    def test_zero_capacity_type_is_infeasible(self):
        fleet = make_fleet([
            make_inst("a", {"short_text": 100.0}),
            make_inst("b", {"short_text": 100.0}),
        ], {"short_text": 10.0, "vision": 5.0})
        plan = plan_retirement(fleet)
        self.assertFalse(plan.feasible)


class OrderingStrategyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fleet = load_fleet(_bootstrap.FLEET_JSON)

    def _plan(self, ordering, **kw):
        opts = {"target_utilization": 0.75, "ordering": ordering, **kw}
        return plan_retirement(self.fleet, PlanOptions.from_dict(opts))

    def test_id_strategy_is_sorted(self):
        plan = self._plan("id")
        self.assertEqual(plan.order, sorted(plan.order))
        self.assertEqual(plan.order, [
            "inst-beta-old", "inst-delta-long", "inst-echo-c", "inst-gamma-vision"])

    def test_cold_asc_and_desc(self):
        asc = self._plan("cold_asc").order
        desc = self._plan("cold_desc").order
        # Mean cold costs: beta 0.48 (highest); gamma/delta/echo all 0.30 with
        # tie broken by instance id ascending.
        self.assertEqual(asc[0], "inst-delta-long")
        self.assertEqual(asc[-1], "inst-beta-old")
        self.assertEqual(desc[0], "inst-beta-old")
        # The three 0.30s means tie and break by instance id ascending.
        self.assertEqual(desc[1:], [
            "inst-delta-long", "inst-echo-c", "inst-gamma-vision"])

    def test_safe_first_and_cold_burden_produce_valid_prefixes(self):
        for strategy in ("safe_first", "cold_burden"):
            plan = self._plan(strategy)
            records = verify_plan(self.fleet, plan.to_dict())
            self.assertTrue(all(r["feasible"] for r in records), msg=strategy)

    def test_unknown_ordering_rejected(self):
        with self.assertRaises(ValueError):
            PlanOptions.from_dict({"ordering": "nonsense"})

    def test_target_utilization_range_validated(self):
        with self.assertRaises(ValueError):
            PlanOptions.from_dict({"target_utilization": 1.5})
        with self.assertRaises(ValueError):
            PlanOptions.from_dict({"target_utilization": 0.0})


class ConfidenceTests(unittest.TestCase):
    def test_cap_discounted_by_confidence(self):
        stat = ThroughputStat(input_type="t", rps=100.0, confidence=0.5)
        inst = make_inst("x", {})
        inst.throughput["t"] = stat
        self.assertAlmostEqual(inst.cap("t"), 50.0)

    def test_small_sample_confidence_from_aggregator(self):
        from retire_tool.stats import StatsAggregator, ExecutionRecord
        records = [ExecutionRecord(instance_id="x", input_type="t", duration_s=0.01)
                   for _ in range(8)]
        agg = StatsAggregator(records).throughput_stat("x", "t")
        self.assertEqual(agg.samples, 8)
        self.assertAlmostEqual(agg.rps, 100.0)
        self.assertAlmostEqual(agg.confidence, 8 / 32)
        self.assertAlmostEqual(agg.effective_rps(), 100.0 * 8 / 32)


if __name__ == "__main__":
    unittest.main(verbosity=2)
