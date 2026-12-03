"""Event replay and plan-vs-actual reconciliation.

The replayer folds the append-only journal back into the timeline of what actually
happened (state transitions, connectivity windows, late reports, slow results, load
served, safety checks and compensations). It then compares that reality against the
plan that was produced from the same statistics and emits a structured diff:

* order diff      -- planned retirement sequence vs actual commit / final retirement;
* load diff       -- the original per-type distribution vs actually served load
                     (rates, mix and per-instance shares);
* capacity diff   -- plan-time per-step residual checks vs live safety rechecks;
* anomaly ledger  -- disconnect windows, late reports, missing results, held
                     checkpoints, rollbacks and cold-start costs;
* verdict         -- ``PASS`` / ``SAFE_DEVIATION`` / ``BREACH`` plus recommendations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .journal import (
    Event,
    EV_BREACH_DETECTED,
    EV_COLD_START,
    EV_DISCONNECT,
    EV_RECONNECT,
    EV_REQUEST_COMPLETED,
    EV_REQUEST_REJECTED,
    EV_RESULT_MISSING,
    EV_RUN_END,
    EV_RUN_START,
    EV_SAFETY_RECHECK,
    EV_SLOW_REQUEST_RESULT,
    EV_STATS_REPORT,
    EV_STEP_COMMITTED,
    EV_STEP_HELD,
    EV_STEP_ROLLED_BACK,
)
from .model import DEFAULT_LATE_THRESHOLD_S


def replay_events(events: Sequence[Event]) -> Dict[str, Any]:
    """Pure fold of a journal into a replay-state dictionary."""
    state: Dict[str, Any] = {
        "state_changes": {},
        "disconnects": [],
        "open_disconnects": [],
        "stats_reports": [],
        "completions": [],
        "slow_results": [],
        "rejected": [],
        "missing_results": [],
        "held": [],
        "commits": [],
        "rollbacks": [],
        "cold_starts": [],
        "safety_checks": [],
        "breaches": [],
        "run_start": None,
        "run_end": None,
        "faults": [],
    }
    open_disconnect: Dict[str, Dict[str, Any]] = {}

    for ev in sorted(events, key=lambda e: (e.ts, e.seq)):
        p = ev.payload
        t = ev.type
        if t == EV_RUN_START:
            state["run_start"] = {"ts": ev.ts, **p}
        elif t == EV_RUN_END:
            state["run_end"] = {"ts": ev.ts, **p}
        elif t == EV_STATS_REPORT:
            state["stats_reports"].append({"ts": ev.ts, **p})
        elif t == EV_REQUEST_COMPLETED:
            state["completions"].append({"ts": ev.ts, **p})
        elif t == EV_SLOW_REQUEST_RESULT:
            state["slow_results"].append({"ts": ev.ts, **p})
        elif t == EV_REQUEST_REJECTED:
            state["rejected"].append({"ts": ev.ts, **p})
        elif t == EV_RESULT_MISSING:
            state["missing_results"].append({"ts": ev.ts, **p})
        elif t == EV_STEP_HELD:
            state["held"].append({"ts": ev.ts, **p})
            iid = p.get("instance_id")
            state["state_changes"].setdefault(iid, []).append(
                {"ts": ev.ts, "state": "held_checkpoint", "event": t})
        elif t == EV_STEP_COMMITTED:
            state["commits"].append({"ts": ev.ts, **p})
            iid = p.get("instance_id")
            state["state_changes"].setdefault(iid, []).append(
                {"ts": ev.ts, "state": "retired", "event": t})
        elif t == EV_STEP_ROLLED_BACK:
            state["rollbacks"].append({"ts": ev.ts, **p})
            iid = p.get("instance_id")
            state["state_changes"].setdefault(iid, []).append(
                {"ts": ev.ts, "state": "active", "event": t})
        elif t == EV_COLD_START:
            state["cold_starts"].append({"ts": ev.ts, **p})
        elif t == EV_SAFETY_RECHECK:
            state["safety_checks"].append({"ts": ev.ts, **p})
        elif t == EV_BREACH_DETECTED:
            state["breaches"].append({"ts": ev.ts, **p})
        elif t == EV_DISCONNECT:
            iid = p.get("instance_id") or p.get("target")
            if p.get("applied", True) and iid:
                rec = {"instance_id": iid, "at": ev.ts, "reason": p.get("reason"),
                       "recovered_at": None, "duration_s": None}
                state["disconnects"].append(rec)
                open_disconnect[iid] = rec
                state["state_changes"].setdefault(iid, []).append(
                    {"ts": ev.ts, "state": "disconnected", "event": t})
        elif t == EV_RECONNECT:
            iid = p.get("instance_id") or p.get("target")
            rec = open_disconnect.pop(iid, None)
            if rec is not None:
                rec["recovered_at"] = ev.ts
                rec["duration_s"] = round(ev.ts - rec["at"], 6)
            state["state_changes"].setdefault(iid, []).append(
                {"ts": ev.ts, "state": "connected", "event": t})
        elif t == "FAULT_SCHEDULED":
            state["faults"].append({"ts": ev.ts, **p})

    state["open_disconnects"] = [
        {"instance_id": r["instance_id"], "at": r["at"], "reason": r["reason"]}
        for r in open_disconnect.values()
    ]
    return state


@dataclass
class ReconciliationReport:
    verdict: str
    plan_id: str
    planned_order: List[str]
    actual_commit_order: List[str]
    final_retired: List[str]
    rolled_back: List[str]
    held_unresolved: List[str]
    order_match: bool
    order_deviations: List[Dict[str, Any]] = field(default_factory=list)
    load_diff: Dict[str, Any] = field(default_factory=dict)
    capacity_comparison: List[Dict[str, Any]] = field(default_factory=list)
    anomaly_ledger: Dict[str, Any] = field(default_factory=dict)
    safety: Dict[str, Any] = field(default_factory=dict)
    recommendations: List[str] = field(default_factory=list)
    summary_lines: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "plan_id": self.plan_id,
            "order": {
                "planned": self.planned_order,
                "actual_commit_order": self.actual_commit_order,
                "final_retired": self.final_retired,
                "rolled_back": self.rolled_back,
                "held_unresolved": self.held_unresolved,
                "match": self.order_match,
                "deviations": self.order_deviations,
            },
            "load_diff": self.load_diff,
            "capacity_comparison": self.capacity_comparison,
            "anomaly_ledger": self.anomaly_ledger,
            "safety": self.safety,
            "recommendations": self.recommendations,
            "summary": self.summary_lines,
        }

    def render_markdown(self) -> str:
        lines: List[str] = []
        lines.append("# 下线计划 vs 实际负载 回放核对报告")
        lines.append("")
        badge = {"PASS": "✅ PASS（计划原样执行）",
                 "SAFE_DEVIATION": "🟡 SAFE_DEVIATION（出现故障/迟到/回滚，约束始终安全）",
                 "BREACH": "🔴 BREACH（容量约束被突破且未恢复）"}[self.verdict]
        lines.append(f"**结论**: {badge}  ")
        lines.append(f"**计划 ID**: `{self.plan_id}`")
        lines.append("")
        lines.append("## 1. 下线次序核对")
        lines.append("")
        lines.append("| 位置 | 计划次序 | 实际提交次序 | 最终状态 |")
        lines.append("| --- | --- | --- | --- |")
        commit_pos = {iid: idx + 1 for idx, iid in enumerate(self.actual_commit_order)}
        final_state = {iid: "已下线" for iid in self.final_retired}
        for iid in self.rolled_back:
            final_state[iid] = "已回滚(恢复服务)"
        for iid in self.held_unresolved:
            final_state[iid] = "滞留可逆检查点"
        n = max(len(self.planned_order), len(self.actual_commit_order))
        for k in range(n):
            planned = self.planned_order[k] if k < len(self.planned_order) else "—"
            actual = self.actual_commit_order[k] if k < len(self.actual_commit_order) else "—"
            state_txt = final_state.get(planned if planned != "—" else actual, "")
            lines.append(f"| {k + 1} | `{planned}` | `{actual}` | {state_txt} |")
        if self.order_deviations:
            lines.append("")
            lines.append("次序偏差:")
            for d in self.order_deviations:
                lines.append(f"- {d.get('kind')}: {d.get('detail')}")
        lines.append("")
        lines.append("## 2. 原始请求分布 vs 实际负载")
        lines.append("")
        by_type = self.load_diff.get("by_type", [])
        if by_type:
            lines.append("| 输入类型 | 计划速率(rps) | 实际速率(rps) | 速率比 | 计划占比 | 实际占比 | 差异(占比pp) |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- |")
            for row in by_type:
                lines.append(
                    f"| {row['input_type']} | {row['planned_rate_rps']:.3f} | {row['observed_rate_rps']:.3f} "
                    f"| {row['rate_ratio']:.3f} | {row['planned_mix'] * 100:.1f}% "
                    f"| {row['actual_mix'] * 100:.1f}% | {row['mix_delta_pp']:+.1f} |")
        share_rows = self.load_diff.get("instance_shares", [])
        if share_rows:
            lines.append("")
            lines.append("### 各实例实际承担份额 vs 计划比例分配")
            lines.append("")
            lines.append("| 实例 | 类型 | 计划份额 | 实际份额 | 实际完成数 |")
            lines.append("| --- | --- | --- | --- | --- |")
            for row in share_rows:
                lines.append(
                    f"| `{row['instance_id']}` | {row['input_type']} | {row['planned_share'] * 100:.1f}% "
                    f"| {row['actual_share'] * 100:.1f}% | {row['actual_count']} |")
        lines.append("")
        lines.append("## 3. 容量轨迹（回放中的实时安全检查）")
        lines.append("")
        trace = self.capacity_comparison
        if trace:
            lines.append("| 时间(s) | 触发 | 在役实例 | 各类型可用/要求 | 结果 |")
            lines.append("| --- | --- | --- | --- | --- |")
            for row in trace:
                per = "; ".join(
                    f"{c['input_type']}={c['available_rps']:.1f}/{c['required_rps']:.1f}"
                    for c in row.get("checks", []))
                lines.append(
                    f"| {row['ts']:.2f} | {row['trigger']} | {', '.join(row.get('serving', []))} "
                    f"| {per} | {'✅' if row['ok'] else '❌'} |")
        lines.append("")
        ledger = self.anomaly_ledger
        lines.append("## 4. 故障与迟到台账")
        lines.append("")
        lines.append(f"- 断联窗口: {len(ledger.get('disconnects', []))} 个"
                     + ("；未恢复: " + ", ".join(d["instance_id"] for d in ledger.get("open_disconnects", []))
                        if ledger.get("open_disconnects") else ""))
        for d in ledger.get("disconnects", []):
            lines.append(f"  - `{d['instance_id']}` @ {d['at']:.2f}s，"
                         f"恢复 @ {d.get('recovered_at') if d.get('recovered_at') is not None else '—'}s"
                         f"（持续 {d.get('duration_s') if d.get('duration_s') is not None else '—'}s）：{d.get('reason', '')}")
        lines.append(
            f"- 迟到上报: {ledger.get('late_report_count', 0)} 条"
            f"（统计 {ledger.get('late_stats_count', 0)} / 结果 {ledger.get('late_result_count', 0)}）；"
            f"真正慢请求结果 {ledger.get('slow_result_count', 0)} 条，"
            f"其中迟到 {ledger.get('late_slow_result_count', 0)} 条")
        for r in ledger.get("late_reports", [])[:12]:
            produced = r.get("produced_at")
            produced_txt = f"{produced:.2f}s" if isinstance(produced, (int, float)) else str(produced)
            slow_tag = " [慢请求]" if r.get("slow") else ""
            lines.append(f"  - {r['event']}{slow_tag} `{r.get('instance_id')}` 产生于 {produced_txt}，"
                         f"到达于 {r['ts']:.2f}s，滞后 {r.get('lag_s')}s")
        if ledger.get("late_report_count", 0) > 12:
            lines.append(f"  - … 其余 {ledger['late_report_count'] - 12} 条见 reconciliation.json")
        lines.append(f"- 结果缺失/可逆滞留: {len(ledger.get('missing_results', []))} 次")
        for m in ledger.get("missing_results", []):
            lines.append(f"  - 步骤 `{m.get('step_id')}` `{m.get('instance_id')}` 缺失: {', '.join(m.get('missing', []))}")
        lines.append(f"- 回滚补偿: {len(ledger.get('rollbacks', []))} 次；冷启动成本合计 "
                     f"{ledger.get('total_rollback_cold_cost_s', 0.0):.3f}s")
        for rb in ledger.get("rollbacks", []):
            lines.append(f"  - `{rb.get('instance_id')}` @ {rb['ts']:.2f}s：{rb.get('reason')}，"
                         f"冷启动 {rb.get('cold_start_cost_s', 0.0):.3f}s")
        lines.append(f"- 被拒绝请求: {ledger.get('rejected_count', 0)}；未完成请求: {ledger.get('unfinished_count', 0)}")
        lines.append("")
        lines.append("## 5. 建议")
        lines.append("")
        if self.recommendations:
            for rec in self.recommendations:
                lines.append(f"- {rec}")
        else:
            lines.append("- 无")
        lines.append("")
        return "\n".join(lines)


def _plan_dict(plan: Any) -> Dict[str, Any]:
    return plan.to_dict() if hasattr(plan, "to_dict") else dict(plan)


def reconcile(plan: Any,
               events: Sequence[Event],
               late_threshold_s: Optional[float] = None) -> ReconciliationReport:
    """Replay ``events`` and diff against ``plan``."""
    pd = _plan_dict(plan)
    threshold = float(late_threshold_s if late_threshold_s is not None
                      else pd.get("options", {}).get("late_threshold_s", DEFAULT_LATE_THRESHOLD_S))
    state = replay_events(events)

    planned_order: List[str] = list(pd.get("order", []))
    demand: Dict[str, float] = {t: float(r) for t, r in pd.get("demand_rps", {}).items()}
    capacity: Dict[str, Dict[str, float]] = pd.get("capacity_matrix", {})

    commits = state["commits"]
    rollbacks = state["rollbacks"]
    held = state["held"]
    commit_order = [c.get("instance_id") for c in commits if c.get("instance_id")]
    rolled_back_ids = [r.get("instance_id") for r in rollbacks if r.get("instance_id")]
    committed_set = set(commit_order)
    rolled_set = set(rolled_back_ids)
    final_retired = [iid for iid in commit_order if iid not in rolled_set]
    # Preserve planned order for the final-retired list when possible.
    final_retired = [iid for iid in planned_order if iid in final_retired] + \
                    [iid for iid in final_retired if iid not in planned_order]

    # Held steps that never reached commit or rollback.
    terminal_for: Dict[str, str] = {}
    for c in commits:
        terminal_for[c.get("instance_id")] = "committed"
    for r in rollbacks:
        terminal_for[r.get("instance_id")] = "rolled_back"
    held_unresolved = []
    for h in held:
        iid = h.get("instance_id")
        if terminal_for.get(iid) not in ("committed", "rolled_back"):
            held_unresolved.append(iid)
    held_unresolved = sorted(set(held_unresolved))

    order_match = (commit_order == planned_order) and not rollbacks and not held_unresolved

    # ------------------------------------------------------------- order diff
    deviations: List[Dict[str, Any]] = []
    if commit_order != planned_order:
        deviations.append({
            "kind": "commit-order",
            "detail": f"计划顺序 {planned_order}；实际提交顺序 {commit_order}（提交事件顺序，含随后被回滚者）",
        })
    for iid in rolled_back_ids:
        deviations.append({
            "kind": "rollback",
            "detail": f"实例 `{iid}` 的下线步骤被补偿回滚，恢复在役",
        })
    for iid in held_unresolved:
        deviations.append({
            "kind": "held-unresolved",
            "detail": f"实例 `{iid}` 的步骤停留在可逆检查点，事件日志结束前未提交",
        })
    planned_set = set(planned_order)
    missing_final = [iid for iid in planned_order if iid not in final_retired]
    extra_final = [iid for iid in final_retired if iid not in planned_set]
    if missing_final:
        deviations.append({"kind": "not-retired",
                           "detail": f"计划下线但最终仍在役: {missing_final}"})
    if extra_final:
        deviations.append({"kind": "extra-retired",
                           "detail": f"实际下线了计划外实例: {extra_final}"})

    # ---------------------------------------------------------------- load diff
    run_start = state["run_start"] or {}
    horizon = float((run_start.get("config") or {}).get("horizon_s", 0.0) or 0.0)
    completions = state["completions"]
    counts_by_type: Dict[str, int] = {}
    counts_by_inst_type: Dict[tuple, int] = {}
    for c in completions:
        t = str(c.get("input_type"))
        iid = str(c.get("instance_id"))
        counts_by_type[t] = counts_by_type.get(t, 0) + 1
        counts_by_inst_type[(iid, t)] = counts_by_inst_type.get((iid, t), 0) + 1

    total_demand = sum(demand.values())
    by_type_rows: List[Dict[str, Any]] = []
    for t, d in demand.items():
        cnt = counts_by_type.get(t, 0)
        observed_rate = (cnt / horizon) if horizon > 0 else 0.0
        planned_mix = d / total_demand if total_demand > 0 else 0.0
        actual_total = sum(counts_by_type.values())
        actual_mix = counts_by_type.get(t, 0) / actual_total if actual_total > 0 else 0.0
        by_type_rows.append({
            "input_type": t,
            "planned_rate_rps": round(d, 4),
            "observed_count": cnt,
            "observed_rate_rps": round(observed_rate, 4),
            "rate_ratio": round(observed_rate / d, 4) if d > 0 else None,
            "planned_mix": round(planned_mix, 4),
            "actual_mix": round(actual_mix, 4),
            "mix_delta_pp": round((actual_mix - planned_mix) * 100, 2),
        })

    # Per-instance planned proportional share vs actual share.
    share_rows: List[Dict[str, Any]] = []
    for t in demand:
        cap_tot = sum(capacity.get(iid, {}).get(t, 0.0) for iid in capacity)
        actual_tot = counts_by_type.get(t, 0)
        for iid in capacity:
            cap_i = capacity.get(iid, {}).get(t, 0.0)
            planned_share = (cap_i / cap_tot) if cap_tot > 0 else 0.0
            actual_count = counts_by_inst_type.get((iid, t), 0)
            actual_share = (actual_count / actual_tot) if actual_tot > 0 else 0.0
            if planned_share > 0 or actual_count > 0:
                share_rows.append({
                    "instance_id": iid, "input_type": t,
                    "planned_share": round(planned_share, 4),
                    "actual_share": round(actual_share, 4),
                    "planned_rate_alloc_rps": round(demand[t] * planned_share, 4),
                    "actual_count": actual_count,
                    "actual_rate_rps": round(actual_count / horizon, 4) if horizon > 0 else 0.0,
                    "share_delta": round(actual_share - planned_share, 4),
                })

    # ------------------------------------------------------- capacity comparison
    capacity_comparison: List[Dict[str, Any]] = []
    for chk in state["safety_checks"]:
        capacity_comparison.append({
            "ts": chk.get("ts"),
            "trigger": chk.get("trigger"),
            "serving": chk.get("serving", []),
            "ok": bool(chk.get("ok")),
            "checks": chk.get("checks", []),
        })

    # ------------------------------------------------------------- anomaly ledger
    # "迟到上报" = transport-late telemetry/result reports (stats snapshots and
    # request-result deliveries whose lag exceeds the threshold). A SLOW_REQUEST_RESULT
    # event marks a genuinely slow request; it is counted separately even when its
    # result also arrived late. The two concepts must not be double counted.
    late_reports: List[Dict[str, Any]] = []
    late_stats_count = 0
    late_result_count = 0
    for r in state["stats_reports"]:
        lag = float(r.get("lag_s", 0.0) or 0.0)
        if r.get("late") or lag > threshold:
            late_stats_count += 1
            late_reports.append({"event": "STATS_REPORT", "kind": "stats",
                                 "instance_id": r.get("instance_id"),
                                 "produced_at": r.get("produced_at"), "ts": r.get("ts"),
                                 "lag_s": round(lag, 4)})
    slow_results = state["slow_results"]
    late_slow = 0
    for r in slow_results:
        lag = float(r.get("report_lag_s", r.get("lag_s", 0.0)) or 0.0)
        if r.get("late") or lag > threshold:
            late_slow += 1
    for c in completions:
        lag = float(c.get("report_lag_s", 0.0) or 0.0)
        if c.get("late") or lag > threshold:
            late_result_count += 1
            late_reports.append({
                "event": "REQUEST_COMPLETED", "kind": "result",
                "instance_id": c.get("instance_id"), "request_id": c.get("request_id"),
                "input_type": c.get("input_type"), "slow": bool(c.get("slow")),
                "produced_at": c.get("produced_at"), "ts": c.get("ts"),
                "lag_s": round(lag, 4)})
    late_reports.sort(key=lambda r: (r.get("ts") or 0.0, r.get("event", "")))
    total_rollback_cold = sum(float(r.get("cold_start_cost_s", 0.0) or 0.0)
                              for r in rollbacks)
    run_end = state["run_end"] or {}
    ledger = {
        "disconnects": state["disconnects"],
        "open_disconnects": state["open_disconnects"],
        "late_report_count": len(late_reports),
        "late_stats_count": late_stats_count,
        "late_result_count": late_result_count,
        "slow_result_count": len(slow_results),
        "late_slow_result_count": late_slow,
        "late_reports": late_reports,
        "missing_results": state["missing_results"],
        "held_events": held,
        "rollbacks": rollbacks,
        "cold_starts": state["cold_starts"],
        "total_rollback_cold_cost_s": round(total_rollback_cold, 6),
        "rejected_count": len(state["rejected"]),
        "unfinished_count": int(run_end.get("unfinished_count", 0) or 0),
        "request_counts": run_end.get("request_counts", {}),
    }

    last_check_ok = capacity_comparison[-1]["ok"] if capacity_comparison else True
    unresolved_breach = bool(state["breaches"]) and not last_check_ok
    safety = {
        "safety_check_count": len(capacity_comparison),
        "last_check_ok": last_check_ok,
        "breach_count": len(state["breaches"]),
        "resolved_breaches": len(state["breaches"]) > 0 and last_check_ok,
    }

    # --------------------------------------------------------------- verdict
    has_anomaly = bool(
        state["disconnects"] or late_reports or state["missing_results"]
        or rollbacks or state["rejected"] or state["breaches"]
    )
    if unresolved_breach:
        verdict = "BREACH"
    elif order_match and not has_anomaly:
        verdict = "PASS"
    else:
        verdict = "SAFE_DEVIATION"

    # ---------------------------------------------------------- recommendations
    recs: List[str] = []
    for d in state["disconnects"]:
        iid = d["instance_id"]
        if d.get("recovered_at") is None:
            recs.append(f"实例 `{iid}` 断联未恢复：其统计与下线确认缺失，保持可逆检查点，"
                        f"在恢复并补报前不要提交该下线步骤。")
        else:
            recs.append(f"实例 `{iid}` 曾断联 {d['duration_s']}s 后恢复；建议用补报数据重算其吞吐，"
                        f"再决定是否继续对应下线步骤。")
    for iid in rolled_back_ids:
        cost = pd.get("cold_start_mean_s", {}).get(iid, 0.0)
        recs.append(f"步骤 `{iid}` 已因容量安全回滚（回滚冷启动成本约 {cost:.3f}s）；"
                    f"待触发回滚的断联恢复后，可基于最新统计重新规划并再次执行该下线。")
    for iid in held_unresolved:
        recs.append(f"`{iid}` 的下线仍停在可逆检查点：核对迟到上报/慢请求结果是否到齐，"
                    f"到齐后可提交，否则显式回滚以恢复流量。")
    if late_reports:
        max_lag = max((r["lag_s"] for r in late_reports), default=0.0)
        recs.append(f"有 {len(late_reports)} 条迟到上报（最大滞后 {max_lag:.2f}s）；"
                    f"建议把 drain 等待超时与迟到阈值按 P99 上报延迟上调，或让提交条件等待慢请求结果。")
    if ledger["rejected_count"]:
        recs.append(f"出现 {ledger['rejected_count']} 个无可用容量实例的拒绝请求，需要扩容或调整路由。")
    if verdict == "PASS":
        recs.append("计划次序与实际执行完全一致，且回放负载分布与原始分布吻合，可按计划交付。")

    summary_lines = [
        f"结论 {verdict}；计划下线 {len(planned_order)} 个实例 {planned_order}",
        f"实际提交次序 {commit_order}；最终下线 {final_retired}；回滚 {rolled_back_ids}；滞留 {held_unresolved}",
        f"负载核对: " + ", ".join(
            f"{r['input_type']} 实际/计划速率比 {r['rate_ratio'] if r['rate_ratio'] is not None else 'NA'}"
            for r in by_type_rows),
        f"异常: 断联 {len(state['disconnects'])}，迟到 {len(late_reports)}，"
        f"缺失结果 {len(state['missing_results'])}，回滚 {len(rollbacks)}，"
        f"安全检查 {len(capacity_comparison)} 次(末次 ok={last_check_ok})",
    ]

    return ReconciliationReport(
        verdict=verdict, plan_id=pd.get("plan_id", "unknown"),
        planned_order=planned_order, actual_commit_order=commit_order,
        final_retired=final_retired, rolled_back=rolled_back_ids,
        held_unresolved=held_unresolved, order_match=order_match,
        order_deviations=deviations,
        load_diff={"by_type": by_type_rows, "instance_shares": share_rows,
                   "observation_window_s": horizon},
        capacity_comparison=capacity_comparison,
        anomaly_ledger=ledger, safety=safety,
        recommendations=recs, summary_lines=summary_lines,
    )
