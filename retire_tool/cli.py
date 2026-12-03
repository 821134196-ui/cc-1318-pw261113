"""Command line interface for the local inference retirement tool.

Examples
--------
``python -m retire_tool plan --fleet examples/fleet.json --out out/plan.json``
``python -m retire_tool calibrate --fleet examples/fleet.json --out out/calibration.json``
``python -m retire_tool simulate --fleet examples/fleet.json --scenario examples/scenario.json --out-dir out/drill``
``python -m retire_tool replay --journal out/drill/events.jsonl --plan out/drill/plan.json --out out/drill/reconciliation.json --markdown out/drill/reconciliation.md``
``python -m retire_tool verify --fleet examples/fleet.json --plan out/drill/plan.json``
``python -m retire_tool demo``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import __version__
from .model import FleetFormatError, load_fleet, write_json
from .planner import PlanOptions, plan_retirement, verify_plan
from .replay import reconcile
from .scenario import (
    ScenarioConfig,
    build_demo_scenario,
    load_scenario,
    replay_from_files,
    run_scenario,
)
from .stats import StatsAggregator, calibrate_instances, read_execution_jsonl

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXAMPLE_FLEET = REPO_ROOT / "examples" / "fleet.json"
DEFAULT_EXAMPLE_SCENARIO = REPO_ROOT / "examples" / "scenario.json"


# -------------------------------------------------------------------------- output
def _print_plan_summary(plan) -> None:
    print(f"计划 {plan.plan_id}  策略={plan.options.ordering}  "
          f"目标利用率={plan.options.target_utilization:.2f}  选集方式={plan.selection}")
    print("原始请求分布 (rps): " + ", ".join(f"{t}={r:.3f}" for t, r in plan.demand.items()))
    print("各类型要求容量 (rps): " + ", ".join(f"{t}={r:.3f}" for t, r in plan.required.items()))
    if not plan.feasible:
        print("❌ 计划不可行:")
        for w in plan.warnings:
            print(f"  - {w}")
        return
    print(f"\n下线次序（共 {len(plan.order)} 个；保留 {len(plan.retained)} 个: {plan.retained}）:")
    print(f"{'#':>2} {'实例':<18} {'版本':<10} {'得分':>8} {'回滚冷启动(s)':>14}  各类型下线后余量(available-required)")
    for step in plan.steps:
        slacks = "  ".join(
            f"{c.input_type}:{c.headroom_rps:+.2f}(util {c.utilization:.2f})"
            for c in step.checks_after)
        print(f"{step.order:>2} {step.instance_id:<18} {step.version:<10} "
              f"{step.score.score:>8.3f} {step.score.rollback_cold_start_s:>14.3f}  {slacks}")
    for w in plan.warnings:
        print(f"提示: {w}")


def _print_report_summary(report) -> None:
    print("\n" + "=" * 72)
    for line in report.summary_lines:
        print(line)
    print("=" * 72)
    print(report.render_markdown().split("\n## 5. 建议")[0])
    print("## 5. 建议")
    for rec in report.recommendations:
        print(f"- {rec}")


# -------------------------------------------------------------------------- commands
def cmd_plan(args: argparse.Namespace) -> int:
    fleet = load_fleet(args.fleet)
    options_dict = dict(fleet.options)
    if args.target_utilization is not None:
        options_dict["target_utilization"] = args.target_utilization
    if args.ordering is not None:
        options_dict["ordering"] = args.ordering
    opts = PlanOptions.from_dict(options_dict)
    plan = plan_retirement(fleet, opts)
    _print_plan_summary(plan)
    if args.out:
        write_json(args.out, plan.to_dict())
        print(f"\n计划已写入: {args.out}")
    return 0 if plan.feasible else 3


def cmd_verify(args: argparse.Namespace) -> int:
    fleet = load_fleet(args.fleet)
    plan_dict = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    records = verify_plan(fleet, plan_dict)
    ok_all = True
    for rec in records:
        status = "✅" if rec["feasible"] else "❌"
        if not rec["feasible"]:
            ok_all = False
        detail = "; ".join(
            f"{c['input_type']} avail={c['available_rps']:.2f} req={c['required_rps']:.2f}"
            for c in rec["checks"])
        print(f"{status} 步骤 {rec['order']} `{rec['instance_id']}` 后剩余 {len(rec['remaining'])} 实例: {detail}")
    if ok_all:
        print(f"\n验证通过: {len(records)} 个下线前缀均满足原始分布约束。")
        return 0
    print("\n验证失败: 存在下线前缀无法接住原始请求分布。", file=sys.stderr)
    return 3


def cmd_collect(args: argparse.Namespace) -> int:
    records = read_execution_jsonl(args.executions)
    aggregator = StatsAggregator(records)
    ids = sorted({r.instance_id for r in records})
    from .model import InstanceStats
    seed_instances = [InstanceStats(instance_id=iid) for iid in ids]
    stats = aggregator.aggregate_all(seed_instances)
    payload = {
        "tool": "retire_tool",
        "source_executions": str(args.executions),
        "record_count": len(records),
        "instances": [s.to_dict() for s in stats],
    }
    out = write_json(args.out, payload) if args.out else None
    print(f"聚合 {len(records)} 条执行记录, {len(stats)} 个实例:")
    for s in stats:
        for t, st in sorted(s.throughput.items()):
            print(f"  {s.instance_id:<18} {t:<12} rps={st.rps:>10.2f} samples={st.samples:<5} "
                  f"mean={st.mean_latency_s*1000:>8.2f}ms p95={st.p95_latency_s*1000:>8.2f}ms")
        if s.cold_start.count:
            print(f"  {s.instance_id:<18} cold-start: count={s.cold_start.count} "
                  f"accumulated={s.cold_start.accumulated_cost:.4f}s mean={s.cold_start.mean_seconds:.4f}s")
    if out:
        print(f"统计片段已写入: {out}（可作为 fleet 文档的 instances 使用）")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    fleet_path = Path(args.fleet) if args.fleet else DEFAULT_EXAMPLE_FLEET
    fleet = load_fleet(fleet_path)
    result = calibrate_instances(fleet.instances, samples_per_type=args.samples, seed=args.seed)
    payload = {
        "tool": "retire_tool",
        "calibration": {
            "seed": args.seed,
            "samples_per_type": args.samples,
            "wall_seconds": round(result.wall_seconds, 4),
            "raw_record_count": len(result.raw_records),
            "per_type_summary": result.per_type_summary,
        },
        "instances": [s.to_dict() for s in result.instances],
    }
    out_path = Path(args.out) if args.out else Path("calibration.json")
    write_json(out_path, payload)
    print(f"真实小模型校准完成: {len(fleet.instances)} 实例 x 4 类型 x {args.samples} 样本, "
          f"墙钟 {result.wall_seconds:.3f}s")
    print(f"{'实例':<18} {'类型':<12} {'实测rps':>12} {'平均延迟(ms)':>14}")
    for key, summary in sorted(result.per_type_summary.items()):
        iid, t = key.split(":", 1)
        print(f"{iid:<18} {t:<12} {summary['measured_rps']:>12.1f} "
              f"{summary['mean_latency_s'] * 1000:>14.3f}")
    print(f"\n校准统计已写入: {out_path}")
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    fleet = load_fleet(args.fleet)
    if args.scenario:
        scenario = load_scenario(args.scenario)
    else:
        scenario = ScenarioConfig.from_dict(build_demo_scenario())
    out_dir = Path(args.out_dir) if args.out_dir else Path("retire_output/run")
    result = run_scenario(fleet, scenario, out_dir=out_dir)
    paths = paths_existing(out_dir)
    _print_plan_summary(result.plan)
    _print_report_summary(result.report)
    print(f"\n产物目录: {out_dir}")
    for name, path in paths.items():
        print(f"  - {name}: {path}")
    return 3 if result.report.verdict == "BREACH" else 0


def paths_existing(out_dir: Path) -> Dict[str, Path]:
    return {name: out_dir / fname for name, fname in
            [("plan", "plan.json"), ("reconciliation", "reconciliation.json"),
             ("reconciliation_md", "reconciliation.md"), ("events", "events.jsonl"),
             ("scenario", "scenario.json")] if (out_dir / fname).exists()}


def cmd_replay(args: argparse.Namespace) -> int:
    report = replay_from_files(args.journal, args.plan,
                               late_threshold_s=args.late_threshold)
    if args.out:
        write_json(args.out, report.to_dict())
        print(f"回放核对 JSON 已写入: {args.out}")
    if args.markdown:
        Path(args.markdown).write_text(report.render_markdown(), encoding="utf-8")
        print(f"Markdown 报告已写入: {args.markdown}")
    if not args.out and not args.markdown:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        _print_report_summary(report)
    return 3 if report.verdict == "BREACH" else 0


def cmd_demo(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir) if args.out_dir else Path("retire_output/demo")
    out_dir.mkdir(parents=True, exist_ok=True)
    fleet_path = Path(args.fleet) if args.fleet else (
        DEFAULT_EXAMPLE_FLEET if DEFAULT_EXAMPLE_FLEET.exists() else Path("examples/fleet.json"))
    scenario_path = Path(args.scenario) if args.scenario else (
        DEFAULT_EXAMPLE_SCENARIO if DEFAULT_EXAMPLE_SCENARIO.exists() else Path("examples/scenario.json"))

    print("=" * 72)
    print("步骤 1/3  用捆绑的真实小模型产生执行统计 (calibrate)")
    print("=" * 72)
    fleet = load_fleet(fleet_path)
    cal = calibrate_instances(fleet.instances, samples_per_type=args.samples, seed=20261203)
    cal_payload = {
        "tool": "retire_tool",
        "calibration": {"wall_seconds": round(cal.wall_seconds, 4),
                        "raw_record_count": len(cal.raw_records),
                        "per_type_summary": cal.per_type_summary},
        "instances": [s.to_dict() for s in cal.instances],
    }
    cal_path = write_json(out_dir / "calibration.json", cal_payload)
    for key, summary in sorted(cal.per_type_summary.items())[:8]:
        iid, t = key.split(":", 1)
        print(f"  实测 {iid} / {t}: {summary['measured_rps']:.1f} rps, "
              f"mean {summary['mean_latency_s'] * 1000:.3f} ms")
    print(f"  ... 完整校准结果: {cal_path}")

    print("\n" + "=" * 72)
    print("步骤 2/3  基于真实实测吞吐做规划（自动派生原始分布）")
    print("=" * 72)
    # Derive a demand vector that exercises the same per-type capacity structure
    # using the calibrated rates themselves.
    total_cap: Dict[str, float] = {}
    for inst in cal.instances:
        for t, stat in inst.throughput.items():
            total_cap[t] = total_cap.get(t, 0.0) + stat.effective_rps()
    auto_rates = {t: round(0.45 * cap, 3) for t, cap in total_cap.items()}
    from .model import FleetSpec, TrafficProfile
    cal_fleet = FleetSpec(traffic=TrafficProfile(rates_override=auto_rates),
                          instances=cal.instances,
                          options={"target_utilization": 0.75, "ordering": "ops"})
    cal_plan = plan_retirement(cal_fleet)
    _print_plan_summary(cal_plan)
    write_json(out_dir / "plan-calibrated.json", cal_plan.to_dict())

    print("\n" + "=" * 72)
    print("步骤 3/3  故障演练 + 事件回放核对 (disconnect / late reports / rollback)")
    print("=" * 72)
    scenario = load_scenario(scenario_path) if scenario_path.exists() else \
        ScenarioConfig.from_dict(build_demo_scenario())
    result = run_scenario(fleet, scenario, out_dir=out_dir / "drill")
    _print_plan_summary(result.plan)
    _print_report_summary(result.report)
    md_path = out_dir / "drill" / "reconciliation.md"
    print(f"\n演示产物目录: {out_dir}")
    print(f"  - 真实模型校准统计: {cal_path}")
    print(f"  - 实测统计上的规划: {out_dir / 'plan-calibrated.json'}")
    print(f"  - 演练计划/日志/报告: {out_dir / 'drill'}")
    print(f"  - 回放核对 Markdown: {md_path}")
    return 3 if result.report.verdict == "BREACH" else 0


# -------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="retire-tool",
        description="本地推理版本下线工具: 基于实测冷启动成本与分类型吞吐生成下线次序, "
                    "在容量约束下处理断联/迟到上报/缺失结果, 并回放核对计划与实际负载。")
    parser.add_argument("--version", action="version", version=f"retire_tool {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="根据舰队统计与原始分布生成下线次序")
    p_plan.add_argument("--fleet", required=True, help="舰队+流量 JSON")
    p_plan.add_argument("--out", help="计划 JSON 输出路径")
    p_plan.add_argument("--target-utilization", type=float, default=None,
                        help="目标利用率(默认取 fleet.plan_options 或 0.75)")
    p_plan.add_argument("--ordering", choices=list(
        ["ops", "safe_first", "cold_burden", "cold_asc", "cold_desc", "id"]), default=None)
    p_plan.set_defaults(func=cmd_plan)

    p_verify = sub.add_parser("verify", help="逐前缀校验计划是否满足容量约束")
    p_verify.add_argument("--fleet", required=True)
    p_verify.add_argument("--plan", required=True)
    p_verify.set_defaults(func=cmd_verify)

    p_collect = sub.add_parser("collect", help="把原始执行记录 JSONL 聚合为实例统计")
    p_collect.add_argument("--executions", required=True)
    p_collect.add_argument("--out", help="统计 JSON 输出路径")
    p_collect.set_defaults(func=cmd_collect)

    p_cal = sub.add_parser("calibrate", help="运行捆绑的真实小模型产生分类型吞吐统计")
    p_cal.add_argument("--fleet", help="舰队 JSON(默认 examples/fleet.json)")
    p_cal.add_argument("--out", default="calibration.json")
    p_cal.add_argument("--samples", type=int, default=48)
    p_cal.add_argument("--seed", type=int, default=20261203)
    p_cal.set_defaults(func=cmd_calibrate)

    p_sim = sub.add_parser("simulate", help="运行声明式故障演练并产出计划/日志/回放报告")
    p_sim.add_argument("--fleet", required=True)
    p_sim.add_argument("--scenario", help="场景 JSON(默认内置 canonical 场景)")
    p_sim.add_argument("--out-dir", default="retire_output/run")
    p_sim.set_defaults(func=cmd_simulate)

    p_rep = sub.add_parser("replay", help="回放事件日志并核对计划与实际负载差异")
    p_rep.add_argument("--journal", required=True)
    p_rep.add_argument("--plan", required=True)
    p_rep.add_argument("--out", help="核对报告 JSON 输出路径")
    p_rep.add_argument("--markdown", help="Markdown 报告输出路径")
    p_rep.add_argument("--late-threshold", type=float, default=None)
    p_rep.set_defaults(func=cmd_replay)

    p_demo = sub.add_parser("demo", help="一键端到端演示: 真实校准 + 规划 + 故障演练 + 回放")
    p_demo.add_argument("--out-dir", default="retire_output/demo")
    p_demo.add_argument("--fleet")
    p_demo.add_argument("--scenario")
    p_demo.add_argument("--samples", type=int, default=32)
    p_demo.set_defaults(func=cmd_demo)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, FleetFormatError, ValueError, KeyError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
