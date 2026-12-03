"""Constraint-safe retirement planning.

The planner turns measured per-instance statistics into an *ordered* decommission
sequence. The hard constraint is vector-valued: for every original request input
type ``t``, the fleet left after a retirement step must still provide enough measured
throughput to carry the original distribution at the configured target utilization::

    sum_{i in survivors} capacity[i, t] >= demand[t] / target_utilization   for all t

The retirement *set* is chosen to retire as many instances as safely possible
(maximum-cardinality feasible retirement set; exact branch-and-bound for small local
fleets, greedy elimination for large ones), with a tie-break that prefers retiring
instances carrying the largest accumulated cold-start burden / greatest age.

The *order* inside that set is ranked by a transparent cost-aware score that mixes:

* ``slack``       -- how much coverage headroom remains after this step (safer first);
* ``cold_burden`` -- the instance's own accumulated cold-start cost (expensive history,
                      i.e. an old costly version worth retiring early);
* ``age``         -- model/version age;
* ``undo_cost``   -- the mean cold-start cost needed to reverse the step (a rollback);
                      high undo cost pushes an instance *later* so cheaply-reversible
                      steps validate the drain first.

Every emitted step carries the full per-type capacity check and the rollback cost, so
the ordering is explainable from the execution statistics.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .model import FleetSpec, InstanceStats, TrafficProfile

ORDERING_STRATEGIES = ("ops", "safe_first", "cold_burden", "cold_asc", "cold_desc", "id")


@dataclass
class PlanOptions:
    target_utilization: float = 0.75
    ordering: str = "ops"
    w_slack: float = 0.45
    w_cold_burden: float = 0.25
    w_age: float = 0.10
    w_undo: float = 0.20
    max_exact_instances: int = 18

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "PlanOptions":
        data = data or {}
        ordering = str(data.get("ordering", "ops"))
        if ordering not in ORDERING_STRATEGIES:
            raise ValueError(f"未知 ordering={ordering!r}, 可选: {ORDERING_STRATEGIES}")
        tu = float(data.get("target_utilization", 0.75))
        if not (0.05 <= tu <= 1.0):
            raise ValueError("target_utilization 必须在 [0.05, 1.0] 之间")
        return cls(
            target_utilization=tu,
            ordering=ordering,
            w_slack=float(data.get("w_slack", 0.45)),
            w_cold_burden=float(data.get("w_cold_burden", 0.25)),
            w_age=float(data.get("w_age", 0.10)),
            w_undo=float(data.get("w_undo", 0.20)),
            max_exact_instances=int(data.get("max_exact_instances", 18)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_utilization": self.target_utilization,
            "ordering": self.ordering,
            "w_slack": self.w_slack,
            "w_cold_burden": self.w_cold_burden,
            "w_age": self.w_age,
            "w_undo": self.w_undo,
            "max_exact_instances": self.max_exact_instances,
        }


@dataclass
class TypeCheck:
    input_type: str
    demand_rps: float
    required_rps: float
    available_rps: float
    utilization: float       # demand / available (fraction of measured capacity used)
    headroom_rps: float      # available - required
    feasible: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_type": self.input_type,
            "demand_rps": round(self.demand_rps, 6),
            "required_rps": round(self.required_rps, 6),
            "available_rps": round(self.available_rps, 6),
            "utilization": round(self.utilization, 4),
            "headroom_rps": round(self.headroom_rps, 6),
            "feasible": self.feasible,
        }


@dataclass
class StepScore:
    score: float
    components: Dict[str, float]
    rollback_cold_start_s: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": round(self.score, 6),
            "components": {
                k: (round(v, 6) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                for k, v in self.components.items()
            },
            "rollback_cold_start_s": round(self.rollback_cold_start_s, 6),
        }


@dataclass
class PlanStep:
    order: int
    instance_id: str
    model: str
    version: str
    score: StepScore
    checks_after: List[TypeCheck]
    retained_after: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "order": self.order,
            "instance_id": self.instance_id,
            "model": self.model,
            "version": self.version,
            "score": self.score.to_dict(),
            "checks_after": [c.to_dict() for c in self.checks_after],
            "retained_after": list(self.retained_after),
        }


@dataclass
class RetirementPlan:
    plan_id: str
    created_at: float
    options: PlanOptions
    demand: Dict[str, float]
    required: Dict[str, float]
    order: List[str]
    steps: List[PlanStep]
    retained: List[str]
    feasible: bool
    selection: str
    warnings: List[str]
    capacity_matrix: Dict[str, Dict[str, float]]
    cold_start_mean: Dict[str, float]
    cold_start_accumulated: Dict[str, float]

    @property
    def retirement_set(self) -> List[str]:
        return list(self.order)

    def step_for(self, instance_id: str) -> Optional[PlanStep]:
        for step in self.steps:
            if step.instance_id == instance_id:
                return step
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "created_at": self.created_at,
            "tool": "retire_tool",
            "options": self.options.to_dict(),
            "demand_rps": {t: round(r, 6) for t, r in self.demand.items()},
            "required_rps": {t: round(r, 6) for t, r in self.required.items()},
            "order": list(self.order),
            "retired": list(self.order),
            "retained": list(self.retained),
            "feasible": self.feasible,
            "selection": self.selection,
            "warnings": list(self.warnings),
            "steps": [s.to_dict() for s in self.steps],
            "capacity_matrix": {
                iid: {t: round(c, 6) for t, c in caps.items()}
                for iid, caps in self.capacity_matrix.items()
            },
            "cold_start_mean_s": {k: round(v, 6) for k, v in self.cold_start_mean.items()},
            "cold_start_accumulated_s": {k: round(v, 6) for k, v in self.cold_start_accumulated.items()},
        }


# ---------------------------------------------------------------------------
# Capacity / constraint helpers
# ---------------------------------------------------------------------------
def build_capacity_matrix(instances: Sequence[InstanceStats],
                          types: Sequence[str]) -> Dict[str, Dict[str, float]]:
    return {inst.instance_id: {t: inst.cap(t) for t in types} for inst in instances}


def coverage_check(ids: Sequence[str],
                   capacity: Dict[str, Dict[str, float]],
                   demand: Dict[str, float],
                   target_utilization: float) -> List[TypeCheck]:
    checks: List[TypeCheck] = []
    for t, d in demand.items():
        required = d / target_utilization if target_utilization > 0 else d
        available = sum(capacity.get(i, {}).get(t, 0.0) for i in ids)
        utilization = (d / available) if available > 0 else float("inf")
        checks.append(TypeCheck(
            input_type=t,
            demand_rps=d,
            required_rps=required,
            available_rps=available,
            utilization=utilization,
            headroom_rps=available - required,
            feasible=available + 1e-9 >= required,
        ))
    return checks


def covers(ids: Sequence[str], capacity: Dict[str, Dict[str, float]],
           required: Dict[str, float]) -> bool:
    for t, req in required.items():
        total = sum(capacity.get(i, {}).get(t, 0.0) for i in ids)
        if total + 1e-9 < req:
            return False
    return True


def _min_max_norm(values: Dict[str, float]) -> Dict[str, float]:
    if not values:
        return {}
    lo = min(values.values())
    hi = max(values.values())
    if hi - lo <= 1e-12:
        return {k: 0.0 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


def _static_components(instances: Sequence[InstanceStats]) -> Dict[str, Dict[str, float]]:
    burden = {i.instance_id: i.cold_start.accumulated_cost for i in instances}
    age = {i.instance_id: float(i.age_days) for i in instances}
    undo = {i.instance_id: i.cold_start.mean_seconds for i in instances}
    bn, an, un = _min_max_norm(burden), _min_max_norm(age), _min_max_norm(undo)
    out: Dict[str, Dict[str, float]] = {}
    for inst in instances:
        iid = inst.instance_id
        out[iid] = {
            "cold_burden": bn.get(iid, 0.0),
            "age": an.get(iid, 0.0),
            "undo_cost": un.get(iid, 0.0),
            "raw_cold_accumulated_s": burden[iid],
            "raw_cold_mean_s": undo[iid],
        }
    return out


def _retire_value(iid: str, static: Dict[str, Dict[str, float]]) -> float:
    """Set-selection tie-break: prefer retiring high cold-burden / old instances."""
    c = static[iid]
    return 0.7 * c["cold_burden"] + 0.3 * c["age"]


def order_retirement(retirement_set: Sequence[str],
                     instances: Sequence[InstanceStats],
                     capacity: Dict[str, Dict[str, float]],
                     required: Dict[str, float],
                     options: PlanOptions,
                     static: Optional[Dict[str, Dict[str, float]]] = None) -> List[Tuple[str, StepScore]]:
    """Rank the chosen retirement set into the final ordered sequence.

    Scores are computed in one pass with components normalized across the retirement
    set, so the reported score is comparable across steps and the order is a stable
    sort (score desc, instance id asc). Every prefix is feasible because the final
    retained set already covers every constraint and prefix survivors are a superset
    of it.
    """
    by_id = {i.instance_id: i for i in instances}
    ids = list(retirement_set)
    all_ids = set(by_id.keys())

    if options.ordering == "id":
        return [(iid, StepScore(1.0, {"strategy": "id"}, by_id[iid].cold_start.mean_seconds))
                for iid in sorted(ids)]
    if options.ordering == "cold_asc":
        seq = sorted(ids, key=lambda i: (by_id[i].cold_start.mean_seconds, i))
        return [(iid, StepScore(
            -by_id[iid].cold_start.mean_seconds,
            {"cold_mean_s": by_id[iid].cold_start.mean_seconds},
            by_id[iid].cold_start.mean_seconds)) for iid in seq]
    if options.ordering == "cold_desc":
        seq = sorted(ids, key=lambda i: (-by_id[i].cold_start.mean_seconds, i))
        return [(iid, StepScore(
            by_id[iid].cold_start.mean_seconds,
            {"cold_mean_s": by_id[iid].cold_start.mean_seconds},
            by_id[iid].cold_start.mean_seconds)) for iid in seq]

    # Raw, statistics-grounded components for every candidate.
    raw: Dict[str, Dict[str, float]] = {}
    for iid in ids:
        after_full_fleet = all_ids - {iid}
        post_removal_slack = [
            sum(capacity.get(j, {}).get(t, 0.0) for j in after_full_fleet) - req
            for t, req in required.items()
        ]
        inst = by_id[iid]
        raw[iid] = {
            "slack": min(post_removal_slack) if post_removal_slack else 0.0,
            "cold_burden": inst.cold_start.accumulated_cost,
            "age": float(inst.age_days),
            "undo_cost": inst.cold_start.mean_seconds,
        }
    norms = {
        key: _min_max_norm({iid: raw[iid][key] for iid in ids})
        for key in ("slack", "cold_burden", "age", "undo_cost")
    }

    scored: List[Tuple[str, float, Dict[str, float]]] = []
    for iid in ids:
        comp = {key: norms[key][iid] for key in norms}
        comp.update({f"raw_{key}": round(raw[iid][key], 6) for key in raw[iid]})
        if options.ordering == "safe_first":
            score = norms["slack"][iid]
        elif options.ordering == "cold_burden":
            score = norms["cold_burden"][iid]
        else:  # "ops"
            score = (
                options.w_slack * norms["slack"][iid]
                + options.w_cold_burden * norms["cold_burden"][iid]
                + options.w_age * norms["age"][iid]
                - options.w_undo * norms["undo_cost"][iid]
            )
        comp["score"] = score
        scored.append((iid, score, comp))
    scored.sort(key=lambda x: (-x[1], x[0]))
    return [
        (iid, StepScore(score=score, components=comp,
                        rollback_cold_start_s=by_id[iid].cold_start.mean_seconds))
        for iid, score, comp in scored
    ]


# ---------------------------------------------------------------------------
# Exact maximum-cardinality retirement set (branch and bound)
# ---------------------------------------------------------------------------
def _greedy_retirement_order(instances: Sequence[InstanceStats],
                             capacity: Dict[str, Dict[str, float]],
                             required: Dict[str, float],
                             options: PlanOptions,
                             static: Dict[str, Dict[str, float]]) -> List[str]:
    ids = [i.instance_id for i in instances]
    remaining = set(ids)
    order: List[str] = []
    while True:
        feasible_candidates = [
            i for i in remaining
            if covers(remaining - {i}, capacity, required)
        ]
        if not feasible_candidates:
            break
        # Rank with the same dynamic ops score used for the final ordering.
        pseudo_set = list(remaining)
        ranked = order_retirement(feasible_candidates, instances, capacity, required,
                                  options, static)
        pick = ranked[0][0]
        order.append(pick)
        remaining.remove(pick)
    return order


def _exact_retirement_set(instances: Sequence[InstanceStats],
                          capacity: Dict[str, Dict[str, float]],
                          required: Dict[str, float],
                          static: Dict[str, Dict[str, float]]) -> Tuple[List[str], str]:
    """Find the max-cardinality R whose complement covers all requirements.

    Lexicographic objective: maximize ``|R|`` then maximize
    ``sum _retire_value(i)`` over R. Returns ``(retired_ids, selection_kind)``.
    """
    ids = [i.instance_id for i in instances]
    # Search high-capacity instances first so coverage is reached early.
    search_order = sorted(
        ids, key=lambda i: -sum(capacity.get(i, {}).get(t, 0.0) for t in required)
    )
    values = {i: _retire_value(i, static) for i in ids}

    # Greedy solution seeds the branch-and-bound best.
    greedy_opts = PlanOptions(ordering="ops")
    greedy_order = _greedy_retirement_order(instances, capacity, required, greedy_opts, static)
    best_R = set(greedy_order)
    best_key = (len(best_R), sum(values[i] for i in best_R))

    cap_vec = {t: 0.0 for t in required}
    n = len(search_order)

    def dfs(k: int, cur_cap: Dict[str, float], surv_count: int,
            ret_value: float, retired_decided: List[str]) -> None:
        nonlocal best_R, best_key
        if all(cur_cap[t] + 1e-9 >= req for t, req in required.items()):
            # Selected survivors already cover everything; every undecided instance
            # can be retired.
            undecided = search_order[k:]
            R = set(retired_decided) | set(undecided)
            key = (len(R), ret_value + sum(values[i] for i in undecided))
            if key > best_key:
                best_key = key
                best_R = R
            return
        if k == n:
            return
        # Prune: any completion keeps at least ``surv_count`` survivors; the best
        # known solution already retires ``best_key[0]`` instances, i.e. keeps
        # ``n - best_key[0]`` survivors.
        if surv_count > n - best_key[0]:
            return

        iid = search_order[k]
        # Branch A: retire this instance.
        retired_decided.append(iid)
        dfs(k + 1, cur_cap, surv_count, ret_value + values[iid], retired_decided)
        retired_decided.pop()

        # Branch B: keep it as a survivor.
        new_cap = {t: cur_cap[t] + capacity.get(iid, {}).get(t, 0.0) for t in required}
        dfs(k + 1, new_cap, surv_count + 1, ret_value, retired_decided)

    dfs(0, cap_vec, 0, 0.0, [])
    return [i for i in ids if i in best_R], "exact-max-cardinality"


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def plan_retirement(fleet: FleetSpec,
                     options: Optional[PlanOptions | Dict[str, Any]] = None) -> RetirementPlan:
    if isinstance(options, PlanOptions):
        opts = options
    else:
        opts = PlanOptions.from_dict(options if options is not None else fleet.options)

    traffic: TrafficProfile = fleet.traffic
    demand = {t: r for t, r in traffic.rate_vector().items() if r > 0}
    types = sorted(demand.keys())
    required = {t: demand[t] / opts.target_utilization for t in types}
    capacity = build_capacity_matrix(fleet.instances, types)
    static = _static_components(fleet.instances)
    by_id = {i.instance_id: i for i in fleet.instances}
    warnings: List[str] = []

    global_checks = coverage_check([i.instance_id for i in fleet.instances],
                                   capacity, demand, opts.target_utilization)
    global_feasible = all(c.feasible for c in global_checks)
    for c in global_checks:
        if c.available_rps <= 0:
            warnings.append(f"输入类型 {c.input_type} 在所有实例上都没有测量吞吐, 无法满足需求 {c.demand_rps:.3f} rps")
        elif not c.feasible:
            warnings.append(
                f"输入类型 {c.input_type} 总容量 {c.available_rps:.3f} < 要求 {c.required_rps:.3f} "
                f"(需求 {c.demand_rps:.3f} @ 目标利用率 {opts.target_utilization:.2f}); "
                f"即使全部实例在线也接不住原始分布")

    if not global_feasible:
        return RetirementPlan(
            plan_id=f"plan-{uuid.uuid4().hex[:12]}", created_at=time.time(),
            options=opts, demand=demand, required=required,
            order=[], steps=[], retained=[i.instance_id for i in fleet.instances],
            feasible=False, selection="none", warnings=warnings,
            capacity_matrix=capacity,
            cold_start_mean={i.instance_id: i.cold_start.mean_seconds for i in fleet.instances},
            cold_start_accumulated={i.instance_id: i.cold_start.accumulated_cost for i in fleet.instances},
        )

    n = len(fleet.instances)
    if n <= opts.max_exact_instances and opts.ordering != "greedy":
        retirement_set, selection = _exact_retirement_set(
            fleet.instances, capacity, required, static)
    else:
        order = _greedy_retirement_order(fleet.instances, capacity, required, opts, static)
        retirement_set = order
        selection = "greedy-elimination"

    # Order the chosen set with the cost-aware ranking.
    ranked = order_retirement(retirement_set, fleet.instances, capacity, required, opts, static)
    order = [iid for iid, _ in ranked]

    steps: List[PlanStep] = []
    retired_so_far: List[str] = []
    for idx, (iid, score) in enumerate(ranked, start=1):
        retired_so_far.append(iid)
        retained_after = [i.instance_id for i in fleet.instances if i.instance_id not in retired_so_far]
        checks = coverage_check(retained_after, capacity, demand, opts.target_utilization)
        if not all(c.feasible for c in checks):
            warnings.append(f"内部错误: 第 {idx} 步 {iid} 后的容量检查未通过")
        inst = by_id[iid]
        steps.append(PlanStep(
            order=idx, instance_id=iid, model=inst.model, version=inst.version,
            score=score, checks_after=checks, retained_after=retained_after,
        ))

    retained = [i.instance_id for i in fleet.instances if i.instance_id not in set(order)]
    total_undo = sum(by_id[i].cold_start.mean_seconds for i in order)
    if total_undo > 0:
        warnings.append(
            f"全部 {len(order)} 个下线步骤的可逆回滚(冷启动)总成本约 {total_undo:.3f}s; "
            f"单步回滚成本见各 step.score.rollback_cold_start_s")

    return RetirementPlan(
        plan_id=f"plan-{uuid.uuid4().hex[:12]}", created_at=time.time(),
        options=opts, demand=demand, required=required,
        order=order, steps=steps, retained=retained,
        feasible=True, selection=selection, warnings=warnings,
        capacity_matrix=capacity,
        cold_start_mean={i.instance_id: i.cold_start.mean_seconds for i in fleet.instances},
        cold_start_accumulated={i.instance_id: i.cold_start.accumulated_cost for i in fleet.instances},
    )


def verify_plan(fleet: FleetSpec, plan: RetirementPlan | Dict[str, Any]) -> List[Dict[str, Any]]:
    """Re-check every prefix of a plan against the fleet statistics.

    Accepts either a :class:`RetirementPlan` or its JSON dict. Returns one record per
    planned step with the per-type checks *after* that step; the plan is valid iff all
    records are feasible.
    """
    if isinstance(plan, dict):
        order = list(plan.get("order", []))
        demand = {t: float(r) for t, r in plan.get("demand_rps", {}).items()}
        opts = PlanOptions.from_dict(plan.get("options", {}))
        capacity = {
            iid: {t: float(c) for t, c in caps.items()}
            for iid, caps in plan.get("capacity_matrix", {}).items()
        }
        if not capacity:
            capacity = build_capacity_matrix(fleet.instances, sorted(demand.keys()))
    else:
        order = list(plan.order)
        demand = dict(plan.demand)
        opts = plan.options
        capacity = plan.capacity_matrix

    required = {t: demand[t] / opts.target_utilization for t in demand}
    all_ids = [i.instance_id for i in fleet.instances]
    records: List[Dict[str, Any]] = []
    retired: List[str] = []
    for idx, iid in enumerate(order, start=1):
        retired.append(iid)
        remaining = [x for x in all_ids if x not in set(retired)]
        checks = coverage_check(remaining, capacity, demand, opts.target_utilization)
        records.append({
            "order": idx,
            "instance_id": iid,
            "remaining": remaining,
            "checks": [c.to_dict() for c in checks],
            "feasible": all(c.feasible for c in checks),
        })
    return records
