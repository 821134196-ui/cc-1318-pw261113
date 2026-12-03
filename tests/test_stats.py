"""Tests for execution-stat aggregation and the bundled real TinyModel."""
import unittest

import _bootstrap  # noqa: F401
from retire_tool.model import ColdStartStats
from retire_tool.stats import (
    ExecutionRecord,
    StatsAggregator,
    TinyModel,
    calibrate_instances,
    payload_for_type,
    percentile,
    read_execution_jsonl,
    variant_for_instance,
)
from retire_tool.model import InstanceStats


class PercentileTests(unittest.TestCase):
    def test_percentile_known_values(self):
        self.assertEqual(percentile([], 0.95), 0.0)
        self.assertEqual(percentile([5.0], 0.95), 5.0)
        self.assertAlmostEqual(percentile([1.0, 2.0, 3.0, 4.0], 0.5), 2.5)
        # p95 interpolation between 3 and 4 at pos 2.85 -> 3.85
        self.assertAlmostEqual(percentile([1, 2, 3, 4], 0.95), 3.85)


class ColdStartTests(unittest.TestCase):
    def test_accumulate_mean_and_dict_roundtrip(self):
        cs = ColdStartStats()
        cs.record(0.3)
        cs.record(0.5)
        self.assertEqual(cs.count, 2)
        self.assertAlmostEqual(cs.accumulated_cost, 0.8)
        self.assertAlmostEqual(cs.mean_seconds, 0.4)
        data = cs.to_dict()
        again = ColdStartStats.from_dict(data)
        self.assertAlmostEqual(again.mean_seconds, 0.4)
        self.assertAlmostEqual(again.accumulated_cost, 0.8)

    def test_shorthand_mean_seconds(self):
        cs = ColdStartStats.from_dict({"mean_seconds": 0.25})
        self.assertEqual(cs.count, 1)
        self.assertAlmostEqual(cs.total_seconds, 0.25)


class AggregatorTests(unittest.TestCase):
    def test_throughput_stat_from_records(self):
        records = [
            ExecutionRecord(instance_id="i1", input_type="short_text", duration_s=0.01),
            ExecutionRecord(instance_id="i1", input_type="short_text", duration_s=0.02),
            ExecutionRecord(instance_id="i1", input_type="short_text", duration_s=0.03),
            ExecutionRecord(instance_id="i1", input_type="cold_start", duration_s=9.0,
                            cold_start=True),
            # failed / cold records must be excluded from service stats
            ExecutionRecord(instance_id="i1", input_type="short_text", duration_s=0.01, ok=False),
        ]
        agg = StatsAggregator(records)
        stat = agg.throughput_stat("i1", "short_text")
        self.assertEqual(stat.samples, 3)
        self.assertAlmostEqual(stat.mean_latency_s, 0.02)
        # n / total busy = 3 / 0.06 = 50 rps (single-worker busy rate)
        self.assertAlmostEqual(stat.rps, 50.0)
        # p95 of [0.01, 0.02, 0.03] interpolates at position 1.9 -> 0.029.
        self.assertAlmostEqual(stat.p95_latency_s, 0.029, places=6)
        self.assertAlmostEqual(stat.confidence, min(1.0, 3 / 32))
        cold = agg.cold_start_stats("i1")
        self.assertEqual(cold.count, 1)
        self.assertAlmostEqual(cold.accumulated_cost, 9.0)

    def test_empty_type_returns_zero_stat(self):
        stat = StatsAggregator([]).throughput_stat("nobody", "vision")
        self.assertEqual(stat.rps, 0.0)
        self.assertEqual(stat.samples, 0)


class TinyModelTests(unittest.TestCase):
    def test_deterministic_output(self):
        m1 = TinyModel(variant="stable", seed=42)
        m2 = TinyModel(variant="stable", seed=42)
        payload = payload_for_type("short_text", 7)
        out1 = m1.infer(payload, "short_text")
        out2 = m2.infer(payload, "short_text")
        self.assertEqual(out1.label, out2.label)
        self.assertEqual(out1.logits, out2.logits)
        self.assertAlmostEqual(sum(out1.logits), 1.0, places=9)
        self.assertGreater(out1.score, 0.0)

    def test_heavier_shapes_cost_more_compute_units(self):
        model = TinyModel(variant="stable", seed=1)
        units = {t: model.infer(payload_for_type(t, 3), t).compute_units
                 for t in ("short_text", "long_text", "vision", "batch")}
        # Feature work scales with tokens/patches; the dense path is shared dims.
        self.assertLess(units["short_text"], units["long_text"])
        self.assertLess(units["long_text"], units["vision"])
        self.assertLess(units["vision"], units["batch"])
        # stable dense forward costs 1452 MAC+bias units; each batch item has
        # 12 tokens of feature work and batch runs 12 items.
        self.assertEqual(units["batch"], 12 * (1452 + 12))
        self.assertEqual(units["vision"], 1452 + 96 * 16)

    def test_legacy_variant_is_wider_than_stable(self):
        stable = TinyModel(variant="stable", seed=1)
        legacy = TinyModel(variant="legacy", seed=1)
        payload = payload_for_type("long_text", 1)
        u_stable = stable.infer(payload, "long_text").compute_units
        u_legacy = legacy.infer(payload, "long_text").compute_units
        self.assertGreater(u_legacy, u_stable)

    def test_timed_infer_and_cold_start_measure_positive(self):
        model = TinyModel(variant="longopt", seed=3)
        out, dur = model.timed_infer(payload_for_type("vision", 2), "vision")
        self.assertIsNotNone(out.label)
        self.assertGreater(dur, 0.0)
        cold = model.cold_start()
        self.assertGreater(cold, 0.0)

    def test_variant_resolution_from_tags_and_version(self):
        inst = InstanceStats(instance_id="inst-x", version="1.9.0", tags={})
        self.assertEqual(variant_for_instance(inst), "legacy")
        inst = InstanceStats(instance_id="inst-delta-long", version="2.0.0",
                             role="specialist_long", tags={})
        self.assertEqual(variant_for_instance(inst), "longopt")
        inst = InstanceStats(instance_id="inst-gamma", version="2.0.0",
                             role="specialist_vision", tags={"variant": "visionopt"})
        self.assertEqual(variant_for_instance(inst), "visionopt")
        inst = InstanceStats(instance_id="inst-a", version="2.4.1",
                             tags={"variant": "stable"})
        self.assertEqual(variant_for_instance(inst), "stable")


class CalibrationTests(unittest.TestCase):
    def test_calibrate_small_fleet_produces_real_stats(self):
        instances = [
            InstanceStats(instance_id="cal-a", version="2.4.1",
                          age_days=10, role="anchor",
                          tags={"variant": "stable"},
                          cold_start=ColdStartStats(count=5, total_seconds=2.0,
                                                    last_seconds=0.4)),
            InstanceStats(instance_id="cal-b", version="1.9.0",
                          age_days=400, role="legacy_target",
                          tags={"variant": "legacy"},
                          cold_start=ColdStartStats(count=50, total_seconds=40.0,
                                                    last_seconds=0.8)),
        ]
        result = calibrate_instances(instances, samples_per_type=3, seed=7)
        self.assertEqual(len(result.instances), 2)
        self.assertGreater(len(result.raw_records), 0)
        for inst in result.instances:
            for t in ("short_text", "long_text", "vision", "batch"):
                stat = inst.throughput[t]
                self.assertEqual(stat.samples, 3)
                self.assertGreater(stat.rps, 0.0)
                self.assertGreater(stat.mean_latency_s, 0.0)
            # Accumulated operational cold history is preserved and the fresh
            # calibration cold start is appended.
            self.assertGreaterEqual(inst.cold_start.count, 6 if inst.instance_id == "cal-a" else 51)
            self.assertGreater(inst.cold_start.accumulated_cost, 2.0 if inst.instance_id == "cal-a" else 40.0)
        # Per-type summary keys cover every instance/type.
        self.assertIn("cal-a:vision", result.per_type_summary)

    def test_shipped_sample_executions_file(self):
        records = read_execution_jsonl(_bootstrap.EXECUTIONS_JSONL)
        self.assertGreater(len(records), 100)
        ids = {r.instance_id for r in records}
        self.assertEqual(ids, {"inst-alpha-a", "inst-beta-old", "inst-gamma-vision"})
        agg = StatsAggregator(records)
        stats = agg.aggregate_all([InstanceStats(instance_id=i) for i in sorted(ids)])
        self.assertEqual(len(stats), 3)
        for s in stats:
            self.assertIn("short_text", s.throughput)
            self.assertGreater(s.throughput["short_text"].rps, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
