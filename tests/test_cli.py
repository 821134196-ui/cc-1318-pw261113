"""End-to-end CLI tests (in-process main() with temp output directories)."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import _bootstrap  # noqa: F401
from retire_tool.cli import main


def run_cli(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = main(list(argv))
    return rc, buf.getvalue()


class CliPlanVerifyTests(unittest.TestCase):
    def test_plan_then_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan_path = Path(tmp) / "plan.json"
            rc, out = run_cli(["plan", "--fleet", str(_bootstrap.FLEET_JSON),
                                "--out", str(plan_path)])
            self.assertEqual(rc, 0, msg=out)
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            self.assertEqual(plan["order"][0], "inst-beta-old")
            self.assertTrue(plan["feasible"])

            rc, out = run_cli(["verify", "--fleet", str(_bootstrap.FLEET_JSON),
                                "--plan", str(plan_path)])
            self.assertEqual(rc, 0, msg=out)
            self.assertIn("验证通过", out)

    def test_plan_override_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan_path = Path(tmp) / "plan-id.json"
            rc, _ = run_cli(["plan", "--fleet", str(_bootstrap.FLEET_JSON),
                             "--ordering", "id", "--out", str(plan_path)])
            self.assertEqual(rc, 0)
            order = json.loads(plan_path.read_text(encoding="utf-8"))["order"]
            self.assertEqual(order, sorted(order))


class CliSimulateReplayTests(unittest.TestCase):
    def test_simulate_then_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "drill"
            rc, out = run_cli(["simulate", "--fleet", str(_bootstrap.FLEET_JSON),
                                "--scenario", str(_bootstrap.SCENARIO_JSON),
                                "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0, msg=out)  # SAFE_DEVIATION is not a failure
            for name in ("plan.json", "reconciliation.json", "reconciliation.md",
                         "events.jsonl", "scenario.json"):
                self.assertTrue((out_dir / name).exists(), msg=name)

            rep_json = Path(tmp) / "replay.json"
            rep_md = Path(tmp) / "replay.md"
            rc, out = run_cli(["replay",
                                "--journal", str(out_dir / "events.jsonl"),
                                "--plan", str(out_dir / "plan.json"),
                                "--out", str(rep_json),
                                "--markdown", str(rep_md)])
            self.assertEqual(rc, 0, msg=out)
            report = json.loads(rep_json.read_text(encoding="utf-8"))
            self.assertEqual(report["verdict"], "SAFE_DEVIATION")
            self.assertTrue(rep_md.read_text(encoding="utf-8").startswith("# "))

    def test_replay_without_output_prints_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "drill"
            rc, _ = run_cli(["simulate", "--fleet", str(_bootstrap.FLEET_JSON),
                             "--scenario", str(_bootstrap.SCENARIO_JSON),
                             "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            rc, out = run_cli(["replay", "--journal", str(out_dir / "events.jsonl"),
                               "--plan", str(out_dir / "plan.json")])
            self.assertEqual(rc, 0)
            parsed = json.loads(out)
            self.assertIn("load_diff", parsed)


class CliErrorTests(unittest.TestCase):
    def test_infeasible_fleet_returns_exit_3(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad-fleet.json"
            bad.write_text(json.dumps({
                "traffic": {"window_seconds": 60,
                            "counts": {"short_text": 60000}},
                "plan_options": {"target_utilization": 0.75, "ordering": "ops"},
                "instances": [{
                    "instance_id": "only",
                    "throughput": {"short_text": {"rps": 1.0, "samples": 1,
                                                  "mean_latency_s": 1.0}}},
                ]}), encoding="utf-8")
            rc, out = run_cli(["plan", "--fleet", str(bad)])
            self.assertEqual(rc, 3, msg=out)

    def test_missing_fleet_returns_exit_2(self):
        rc, out = run_cli(["plan", "--fleet", "/nonexistent/retire-fleet.json"])
        self.assertEqual(rc, 2)
        self.assertIn("错误", out)

    def test_unknown_command(self):
        with self.assertRaises(SystemExit) as ctx:
            main(["does-not-exist"])
        self.assertNotEqual(ctx.exception.code, 0)

    def test_version_flag(self):
        with self.assertRaises(SystemExit) as ctx:
            main(["--version"])
        self.assertEqual(ctx.exception.code, 0)


class CliCollectTests(unittest.TestCase):
    def test_collect_shipped_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "collected.json"
            rc, out_txt = run_cli(["collect",
                                    "--executions", str(_bootstrap.EXECUTIONS_JSONL),
                                    "--out", str(out)])
            self.assertEqual(rc, 0, msg=out_txt)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["record_count"], 147)
            self.assertEqual(len(payload["instances"]), 3)
            self.assertIn("short_text", payload["instances"][0]["throughput"])


class CliDemoTests(unittest.TestCase):
    def test_demo_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "demo"
            rc, out = run_cli(["demo", "--out-dir", str(out_dir), "--samples", "2"])
            self.assertEqual(rc, 0, msg=out[-3000:])
            self.assertTrue((out_dir / "calibration.json").exists())
            self.assertTrue((out_dir / "plan-calibrated.json").exists())
            self.assertTrue((out_dir / "drill" / "plan.json").exists())
            self.assertTrue((out_dir / "drill" / "events.jsonl").exists())
            md = out_dir / "drill" / "reconciliation.md"
            self.assertTrue(md.exists())
            cal = json.loads((out_dir / "calibration.json").read_text(encoding="utf-8"))
            self.assertEqual(len(cal["instances"]), 6)
            plan_cal = json.loads((out_dir / "plan-calibrated.json").read_text(encoding="utf-8"))
            self.assertTrue(plan_cal["feasible"])
            drill_rep = json.loads(
                (out_dir / "drill" / "reconciliation.json").read_text(encoding="utf-8"))
            self.assertEqual(drill_rep["verdict"], "SAFE_DEVIATION")


if __name__ == "__main__":
    unittest.main(verbosity=2)
