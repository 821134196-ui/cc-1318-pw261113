"""Declarative fault-drill scenarios and the end-to-end runner.

A scenario is a JSON document with a timing/load configuration and a list of fault
specifications (disconnect partitions, late reports with pinned slow requests,
absolute-time survivor disconnects). :func:`run_scenario` plans from the fleet
statistics, drives the :class:`~retire_tool.runtime.Orchestrator`, persists the journal
and reconciles plan against actual load.

:func:`build_demo_scenario` returns the canonical narrative used by the ``demo`` CLI
command and shipped as ``examples/scenario.json``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .journal import EventJournal, read_journal
from .model import FleetSpec, write_json
from .planner import RetirementPlan, plan_retirement
from .replay import ReconciliationReport, reconcile
from .runtime import Orchestrator, RunConfig


@dataclass
class ScenarioConfig:
    name: str = "scenario"
    seed: int = 20261203
    run: RunConfig = field(default_factory=RunConfig)
    faults: List[Dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ScenarioConfig":
        if not isinstance(data, dict):
            raise ValueError("scenario 文档必须是 JSON 对象")
        run_data = dict(data.get("run", {}) or {})
        seed = int(data.get("seed", run_data.get("seed", 20261203)))
        run_data["seed"] = seed
        faults = data.get("faults", []) or []
        if not isinstance(faults, list):
            raise ValueError("scenario.faults 必须是列表")
        return cls(name=str(data.get("name", "scenario")), seed=seed,
                   run=RunConfig.from_dict(run_data), faults=list(faults))

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "seed": self.seed,
                "run": self.run.to_dict(), "faults": self.faults}


def load_scenario(path: str | Path) -> ScenarioConfig:
    with Path(path).open("r", encoding="utf-8") as fh:
        return ScenarioConfig.from_dict(json.load(fh))


def build_demo_scenario() -> Dict[str, Any]:
    """Canonical fault drill: one disconnect target, one late-reporter with pinned
    slow requests, and an unexpected disconnect of a retained anchor instance."""
    return {
        "name": "canonical-fault-drill",
        "seed": 20261203,
        "run": {
            "horizon_s": 60.0,
            "hard_stop_s": 80.0,
            "plan_start_s": 2.0,
            "step_gap_s": 1.2,
            "drain_timeout_s": 4.0,
            "base_report_delay_s": 0.05,
            "late_threshold_s": 1.0,
            "slow_fraction": 0.06,
            "slow_multiplier": [3.0, 8.0],
            "jitter": [0.7, 1.3],
            "stats_interval_s": 5.0,
        },
        "faults": [
            {
                "kind": "disconnect",
                "target": "role:disconnect_target",
                "trigger": "step_drain_started",
                "delay_s": 0.1,
                "duration_s": 26.0,
                "pin_slow": {"count": 2, "type": "long_text", "multiplier": [12.0, 20.0]},
                "reason": "下线目标刚进入排空即断联(心跳丢失, 上报通道分区), 且仍有2个长文本慢请求在执行",
            },
            {
                "kind": "late_reports",
                "target": "role:late_reporter",
                "trigger": "step_drain_started",
                "delay_s": 8.0,
                "apply_to": ["result", "drain_ack", "stats"],
                "pin_slow": {"count": 3, "type": "long_text", "multiplier": [10.0, 20.0]},
                "reason": "慢请求结果与排空确认/统计在途延迟 8s 以上, 缺失期间步骤保持可逆",
            },
            {
                "kind": "disconnect",
                "target": "role:survivor_anchor",
                "at_s": 26.0,
                "duration_s": 14.0,
                "reason": "保留的锚点实例在收尾阶段意外断联, 触发容量安全巡检与 LIFO 回滚",
            },
        ],
    }


@dataclass
class ScenarioResult:
    scenario: ScenarioConfig
    plan: RetirementPlan
    report: ReconciliationReport
    journal: EventJournal
    out_dir: Optional[Path] = None

    def write_artifacts(self, out_dir: str | Path) -> Dict[str, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = {
            "plan": write_json(out / "plan.json", self.plan.to_dict()),
            "reconciliation": write_json(out / "reconciliation.json", self.report.to_dict()),
            "reconciliation_md": out / "reconciliation.md",
            "scenario": write_json(out / "scenario.json", self.scenario.to_dict()),
        }
        (out / "reconciliation.md").write_text(self.report.render_markdown(), encoding="utf-8")
        # The journal already streamed to events.jsonl when constructed with a path.
        journal_path = out / "events.jsonl"
        if self.journal.path is None:
            from .journal import write_journal
            write_journal(journal_path, self.journal.events)
            paths["events"] = journal_path
        else:
            paths["events"] = Path(self.journal.path)
        return paths


def run_scenario(fleet: FleetSpec,
                 scenario: ScenarioConfig | Dict[str, Any] | None = None,
                 *,
                 out_dir: str | Path | None = None,
                 journal_path: str | Path | None = None,
                 plan: Optional[RetirementPlan] = None) -> ScenarioResult:
    """Plan + simulate + replay. If ``out_dir`` is given, all artifacts are written."""
    if scenario is None:
        scenario = ScenarioConfig.from_dict(build_demo_scenario())
    elif isinstance(scenario, dict):
        scenario = ScenarioConfig.from_dict(scenario)

    if plan is None:
        plan = plan_retirement(fleet)
    if not plan.feasible:
        raise ValueError("计划不可行: 舰队容量无法接住原始请求分布; "
                         + "; ".join(plan.warnings))

    out_path = Path(out_dir) if out_dir is not None else None
    if journal_path is None and out_path is not None:
        journal_path = out_path / "events.jsonl"
    journal = EventJournal(journal_path) if journal_path is not None else EventJournal()
    try:
        orch = Orchestrator(plan, fleet.instances, journal,
                            config=scenario.run, faults=scenario.faults)
        orch.run()
        report = reconcile(plan, journal.events,
                           late_threshold_s=scenario.run.late_threshold_s)
    finally:
        journal.close()

    result = ScenarioResult(scenario=scenario, plan=plan, report=report,
                            journal=journal, out_dir=out_path)
    if out_path is not None:
        result.write_artifacts(out_path)
    return result


def replay_from_files(journal_path: str | Path, plan_path: str | Path,
                      late_threshold_s: Optional[float] = None) -> ReconciliationReport:
    from .model import read_json
    plan_dict = read_json(plan_path)
    events = read_journal(journal_path)
    return reconcile(plan_dict, events, late_threshold_s=late_threshold_s)
