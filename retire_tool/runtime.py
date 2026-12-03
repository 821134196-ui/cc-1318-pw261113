"""Discrete-event decommission orchestrator.

The orchestrator models a small fleet of local inference *processes* as in-process
workers behind a transport seam. Each process runs one serial execution lane per input
type -- exactly the granularity of the planner's per-type throughput measurements --
so the vector capacity constraint maps directly onto queueing behavior.

It executes a :class:`~retire_tool.planner.RetirementPlan` step by step and exercises
the failure modes from the task:

* a draining instance keeps finishing in-flight (including slow) requests and their
  results are delivered as events -- possibly late;
* some processes lose connectivity (partition/disconnect): their reports and results
  are buffered in an outbox and flushed on reconnect;
* some reports are delayed in transit (late reports);
* when the evidence needed to commit a step is missing, the step is parked at a
  reversible ``held_checkpoint`` instead of being irreversibly retired;
* if a disconnect of a *surviving* instance breaks the capacity constraint, the
  orchestrator compensates with LIFO rollback of the last committed step, restarting
  the process and paying its measured cold-start cost.

All state changes are appended to an :class:`~retire_tool.journal.EventJournal`, which
is what the replayer consumes.
"""

from __future__ import annotations

import copy
import heapq
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .journal import (
    EventJournal,
    EV_BREACH_DETECTED,
    EV_COLD_START,
    EV_DISCONNECT,
    EV_DRAIN_ACK,
    EV_DRAIN_STARTED,
    EV_FAULT_SCHEDULED,
    EV_REQUEST_COMPLETED,
    EV_REQUEST_REJECTED,
    EV_RECONNECT,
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
from .model import (
    STATE_ACTIVE,
    STATE_DRAINING,
    STATE_HELD,
    STATE_RETIRED,
    InstanceStats,
)
from .planner import RetirementPlan, coverage_check

# Step lifecycle statuses (orchestration-level; distinct from process state).
STEP_PENDING = "pending"
STEP_DRAINING = "draining"
STEP_HELD = "held_checkpoint"
STEP_COMMITTED = "committed"
STEP_ROLLED_BACK = "rolled_back"


@dataclass
class RunConfig:
    horizon_s: float = 60.0            # load-generation window (logical seconds)
    hard_stop_s: float = 80.0          # event processing cutoff
    plan_start_s: float = 2.0           # first step start
    step_gap_s: float = 1.2            # gap after a step reaches sequencing state
    drain_timeout_s: float = 4.0       # wait for drain evidence before holding
    base_report_delay_s: float = 0.05   # normal transport delay
    late_threshold_s: float = 1.0       # replay lateness threshold
    slow_fraction: float = 0.06
    slow_multiplier: tuple = (3.0, 8.0)
    jitter: tuple = (0.7, 1.3)
    stats_interval_s: float = 5.0
    seed: int = 20261203

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "RunConfig":
        data = data or {}
        def pair(key: str, default: tuple) -> tuple:
            val = data.get(key, default)
            if isinstance(val, (list, tuple)) and len(val) == 2:
                return (float(val[0]), float(val[1]))
            return default
        return cls(
            horizon_s=float(data.get("horizon_s", 60.0)),
            hard_stop_s=float(data.get("hard_stop_s", 80.0)),
            plan_start_s=float(data.get("plan_start_s", 2.0)),
            step_gap_s=float(data.get("step_gap_s", 1.2)),
            drain_timeout_s=float(data.get("drain_timeout_s", 4.0)),
            base_report_delay_s=float(data.get("base_report_delay_s", 0.05)),
            late_threshold_s=float(data.get("late_threshold_s", 1.0)),
            slow_fraction=float(data.get("slow_fraction", 0.06)),
            slow_multiplier=pair("slow_multiplier", (3.0, 8.0)),
            jitter=pair("jitter", (0.7, 1.3)),
            stats_interval_s=float(data.get("stats_interval_s", 5.0)),
            seed=int(data.get("seed", 20261203)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "horizon_s": self.horizon_s, "hard_stop_s": self.hard_stop_s,
            "plan_start_s": self.plan_start_s, "step_gap_s": self.step_gap_s,
            "drain_timeout_s": self.drain_timeout_s,
            "base_report_delay_s": self.base_report_delay_s,
            "late_threshold_s": self.late_threshold_s,
            "slow_fraction": self.slow_fraction,
            "slow_multiplier": list(self.slow_multiplier),
            "jitter": list(self.jitter),
            "stats_interval_s": self.stats_interval_s, "seed": self.seed,
        }


@dataclass
class Request:
    request_id: str
    input_type: str
    arrival_ts: float
    instance_id: Optional[str] = None
    enqueued_ts: Optional[float] = None
    started_ts: Optional[float] = None
    produced_ts: Optional[float] = None
    delivered_ts: Optional[float] = None
    service_s: float = 0.0
    slow: bool = False
    pinned: bool = False
    slow_mult: Optional[float] = None
    status: str = "generated"  # generated|queued|running|produced|delivered|rejected


@dataclass
class Lane:
    """One serial execution lane for a single (instance, input type)."""
    input_type: str
    queue: deque = field(default_factory=deque)
    running: Optional[Request] = None

    def idle(self) -> bool:
        return self.running is None and not self.queue


@dataclass
class RuntimeInstance:
    stats: InstanceStats
    state: str = STATE_ACTIVE
    connected: bool = True
    lanes: Dict[str, Lane] = field(default_factory=dict)
    outbox: List[Dict[str, Any]] = field(default_factory=list)
    disconnect_at: Optional[float] = None
    reconnect_at: Optional[float] = None

    def lane(self, input_type: str) -> Lane:
        lane = self.lanes.get(input_type)
        if lane is None:
            lane = Lane(input_type=input_type)
            self.lanes[input_type] = lane
        return lane

    def all_lanes_idle(self) -> bool:
        return all(lane.idle() for lane in self.lanes.values())

    def outstanding(self) -> int:
        return sum(
            1 for lane in self.lanes.values()
            for req in list(lane.queue) + ([lane.running] if lane.running else [])
        )


@dataclass
class StepRuntime:
    instance_id: str
    order: int
    status: str = STEP_PENDING
    drain_started_at: Optional[float] = None
    ack_sent: bool = False     # worker has emitted the drain-ack message
    drain_acked: bool = False  # orchestrator has received the drain-ack message
    held_reason: Optional[str] = None


class Orchestrator:
    """Drive the plan against a simulated fleet and record everything."""

    def __init__(self,
                 plan: RetirementPlan,
                 fleet_instances: Sequence[InstanceStats],
                 journal: EventJournal,
                 config: Optional[RunConfig] = None,
                 faults: Optional[Sequence[Dict[str, Any]]] = None,
                 rng: Optional[random.Random] = None):
        self.plan = plan
        self.journal = journal
        self.cfg = config or RunConfig()
        self.faults = list(faults or [])
        self.rng = rng or random.Random(self.cfg.seed)

        self.heap: List[tuple] = []
        self._heap_seq = 0
        self.now = 0.0

        self.insts: Dict[str, RuntimeInstance] = {
            inst.instance_id: RuntimeInstance(stats=copy.deepcopy(inst))
            for inst in fleet_instances
        }
        self.steps: Dict[str, StepRuntime] = {
            step.instance_id: StepRuntime(instance_id=step.instance_id, order=step.order)
            for step in plan.steps
        }
        self.requests: Dict[str, Request] = {}
        self.committed_order: List[str] = []
        self.rolled_back_order: List[str] = []
        self.breaches: List[Dict[str, Any]] = []
        self._req_counter = 0
        self._pin_counter = 0
        self.finished = False

    # ------------------------------------------------------------------ helpers
    def schedule(self, ts: float, kind: str, **payload: Any) -> None:
        self._heap_seq += 1
        heapq.heappush(self.heap, (float(ts), self._heap_seq, kind, payload))

    def _weighted_choice(self, items: Sequence[RuntimeInstance], weights: Sequence[float]) -> RuntimeInstance:
        total = sum(weights)
        target = self.rng.random() * total
        acc = 0.0
        for item, w in zip(items, weights):
            acc += w
            if target <= acc:
                return item
        return items[-1]

    def _live_capacity(self) -> Dict[str, Dict[str, float]]:
        return {
            iid: {t: (ri.stats.cap(t) if ri.connected else 0.0)
                  for t in self.plan.demand}
            for iid, ri in self.insts.items()
        }

    def _safety_check(self, trigger: str) -> List[Dict[str, Any]]:
        serving = [iid for iid, ri in self.insts.items()
                   if ri.state == STATE_ACTIVE and ri.connected]
        checks = coverage_check(serving, self._live_capacity(), self.plan.demand,
                               self.plan.options.target_utilization)
        ok = all(c.feasible for c in checks)
        self.journal.append(EV_SAFETY_RECHECK, self.now,
                            trigger=trigger, serving=serving,
                            checks=[c.to_dict() for c in checks], ok=ok)
        return [c.to_dict() for c in checks]

    def _target_instance(self, target: str) -> Optional[RuntimeInstance]:
        for ri in self.insts.values():
            if ri.stats.role_matches(str(target)):
                return ri
        return None

    def _late_delay_for(self, ri: RuntimeInstance, produced_ts: float) -> float:
        extra = 0.0
        step = self.steps.get(ri.stats.instance_id)
        # A transport-late fault is scoped to the drain window: once the step has
        # been committed or rolled back the instance is a normal process again and
        # its later traffic must not inherit the spike.
        if step is not None and step.status not in (STEP_DRAINING, STEP_HELD):
            return 0.0
        for f in self.faults:
            if f.get("kind") != "late_reports":
                continue
            if not ri.stats.role_matches(str(f.get("target", ""))):
                continue
            trigger = f.get("trigger", "always")
            if trigger == "step_drain_started":
                if step is None or step.drain_started_at is None:
                    continue
                if produced_ts + 1e-9 < step.drain_started_at:
                    continue
            extra = max(extra, float(f.get("delay_s", 0.0)))
        return extra

    def _worker_send(self, ri: RuntimeInstance, kind: str, data: Dict[str, Any],
                     produced_ts: float) -> None:
        """Transport seam: deliver a worker-originated message (or buffer a partition)."""
        message = {"kind": kind, "data": data, "produced_at": produced_ts}
        if not ri.connected:
            ri.outbox.append(message)
            return
        delay = self.cfg.base_report_delay_s + self._late_delay_for(ri, produced_ts)
        self.schedule(produced_ts + delay, "deliver_message", message=message)

    # --------------------------------------------------------------------- run
    def run(self) -> "Orchestrator":
        self.journal.append(
            EV_RUN_START, 0.0,
            plan_id=self.plan.plan_id, seed=self.cfg.seed,
            config=self.cfg.to_dict(),
            demand_rps=dict(self.plan.demand),
            ordering=self.plan.options.ordering,
            fault_count=len(self.faults),
        )
        self.journal.append("PLAN_SNAPSHOT", 0.0, plan=self.plan.to_dict())

        # Baseline statistics reports (the measured snapshot the plan used).
        for iid, ri in self.insts.items():
            self.journal.append(
                EV_STATS_REPORT, 0.0, instance_id=iid, produced_at=0.0,
                lag_s=0.0, late=False, initial=True, stats=ri.stats.to_dict())
            self.schedule(self.cfg.stats_interval_s, "stats_tick", instance_id=iid)

        self._schedule_load()

        if self.plan.steps:
            self.schedule(self.cfg.plan_start_s, "start_step",
                          instance_id=self.plan.steps[0].instance_id)

        for f in self.faults:
            if f.get("at_s") is not None:
                at = float(f["at_s"])
                self.schedule(at, "apply_disconnect", fault=f)
                if f.get("duration_s") is not None and f.get("kind") == "disconnect":
                    self.schedule(at + float(f["duration_s"]), "apply_reconnect",
                                  target=f.get("target"), reason=f.get("reason", "fault recovery"))

        while self.heap:
            ts, _seq, kind, payload = heapq.heappop(self.heap)
            if ts > self.cfg.hard_stop_s:
                break
            self.now = ts
            handler = getattr(self, f"_on_{kind}", None)
            if handler is None:
                continue
            handler(payload)

        self._finish()
        self.finished = True
        return self

    def _schedule_load(self) -> None:
        for input_type, rate in self.plan.demand.items():
            if rate <= 0:
                continue
            t = 0.0
            while t < self.cfg.horizon_s:
                t += self.rng.expovariate(rate)
                if t >= self.cfg.horizon_s:
                    break
                self._req_counter += 1
                rid = f"req-{self._req_counter:06d}"
                self.requests[rid] = Request(request_id=rid, input_type=input_type, arrival_ts=t)
                self.schedule(t, "arrival", request_id=rid)

    def _finish(self) -> None:
        counts: Dict[str, int] = {}
        unfinished: List[Dict[str, Any]] = []
        for req in self.requests.values():
            counts[req.status] = counts.get(req.status, 0) + 1
            if req.status in ("queued", "running", "produced", "generated"):
                unfinished.append({"request_id": req.request_id, "instance_id": req.instance_id,
                                   "input_type": req.input_type, "status": req.status,
                                   "arrival_ts": round(req.arrival_ts, 4)})
        self.journal.append(
            EV_RUN_END, self.now,
            request_counts=counts,
            total_requests=len(self.requests),
            unfinished=unfinished[:50],
            unfinished_count=len(unfinished),
            committed_order=list(self.committed_order),
            rolled_back_order=list(self.rolled_back_order),
            final_states={iid: ri.state for iid, ri in self.insts.items()},
            connected={iid: ri.connected for iid, ri in self.insts.items()},
            breaches=self.breaches,
        )

    # ------------------------------------------------------------- load / lanes
    def _on_arrival(self, payload: Dict[str, Any]) -> None:
        rid = payload["request_id"]
        req = self.requests[rid]
        eligible = [ri for ri in self.insts.values()
                    if ri.state == STATE_ACTIVE and ri.connected]
        weights = [ri.stats.cap(req.input_type) for ri in eligible]
        if not eligible or sum(weights) <= 0:
            req.status = "rejected"
            self.journal.append(EV_REQUEST_REJECTED, self.now,
                                request_id=rid, input_type=req.input_type,
                                reason="no connected active instance with measured capacity")
            return
        ri = self._weighted_choice(eligible, weights)
        req.instance_id = ri.stats.instance_id
        req.enqueued_ts = self.now
        req.status = "queued"
        if not req.pinned and req.slow_mult is None:
            req.slow = self.rng.random() < self.cfg.slow_fraction
        ri.lane(req.input_type).queue.append(req)
        self._pump(ri, req.input_type)

    def _sample_service_s(self, ri: RuntimeInstance, req: Request) -> float:
        base = ri.stats.mean_service_time_s(req.input_type)
        if req.slow_mult is not None:
            mult = req.slow_mult
        elif req.slow or req.pinned:
            lo, hi = self.cfg.slow_multiplier
            mult = self.rng.uniform(lo, hi)
        else:
            lo, hi = self.cfg.jitter
            mult = self.rng.uniform(lo, hi)
        return max(1e-4, base * mult)

    def _pump(self, ri: RuntimeInstance, input_type: str) -> None:
        lane = ri.lane(input_type)
        if lane.running is not None:
            return
        if not lane.queue:
            return
        req = lane.queue.popleft()
        req.status = "running"
        req.started_ts = self.now
        req.service_s = self._sample_service_s(ri, req)
        produced_at = self.now + req.service_s
        lane.running = req
        self.schedule(produced_at, "produce_complete", request_id=req.request_id)

    def _on_produce_complete(self, payload: Dict[str, Any]) -> None:
        rid = payload["request_id"]
        req = self.requests[rid]
        ri = self.insts[req.instance_id]
        lane = ri.lane(req.input_type)
        req.produced_ts = self.now
        req.status = "produced"
        lane.running = None
        self._worker_send(ri, "result", {
            "request_id": rid,
            "instance_id": ri.stats.instance_id,
            "input_type": req.input_type,
            "arrival_ts": req.arrival_ts,
            "started_ts": req.started_ts,
            "service_s": req.service_s,
            "slow": req.slow or req.pinned,
            "pinned": req.pinned,
        }, produced_ts=self.now)
        # Keep draining this lane.
        self._pump(ri, req.input_type)
        self._maybe_send_drain_ack(ri)

    def _maybe_send_drain_ack(self, ri: RuntimeInstance) -> None:
        """The worker reports drain-complete once every lane is empty."""
        step = self.steps.get(ri.stats.instance_id)
        if step is None or step.status not in (STEP_DRAINING, STEP_HELD):
            return
        if step.ack_sent:
            return
        if not ri.all_lanes_idle():
            return
        step.ack_sent = True
        self._worker_send(ri, "drain_ack", {
            "instance_id": ri.stats.instance_id,
            "order": step.order,
            "queue_empty_at": self.now,
        }, produced_ts=self.now)

    # ------------------------------------------------------------- messages in
    def _on_deliver_message(self, payload: Dict[str, Any]) -> None:
        msg = payload["message"]
        kind = msg["kind"]
        data = msg["data"]
        if kind == "result":
            self._handle_result(data, msg["produced_at"])
        elif kind == "drain_ack":
            self._handle_drain_ack(data, msg["produced_at"])
        elif kind == "stats":
            self._handle_stats(data, msg["produced_at"])

    def _handle_result(self, data: Dict[str, Any], produced_at: float) -> None:
        rid = data["request_id"]
        req = self.requests.get(rid)
        iid = data["instance_id"]
        lag = self.now - produced_at
        is_slow = bool(data.get("slow"))
        is_late = lag > self.cfg.late_threshold_s
        if req is not None:
            req.delivered_ts = self.now
            req.status = "delivered"
        self.journal.append(
            EV_REQUEST_COMPLETED, self.now,
            request_id=rid, instance_id=iid, input_type=data["input_type"],
            arrival_ts=data.get("arrival_ts"), started_ts=data.get("started_ts"),
            produced_at=produced_at, delivered_at=self.now,
            duration_s=data.get("service_s"), slow=is_slow, pinned=bool(data.get("pinned")),
            report_lag_s=round(lag, 6), late=is_late)
        # Only genuinely slow requests get the dedicated slow-result event; the
        # late flag carries delivery lag for every result.
        if is_slow:
            self.journal.append(
                EV_SLOW_REQUEST_RESULT, self.now,
                request_id=rid, instance_id=iid, input_type=data["input_type"],
                duration_s=data.get("service_s"), produced_at=produced_at,
                delivered_at=self.now, report_lag_s=round(lag, 6), late=is_late)
        ri = self.insts.get(iid)
        if ri is not None:
            self._maybe_resolve_step(ri)

    def _handle_drain_ack(self, data: Dict[str, Any], produced_at: float) -> None:
        iid = data["instance_id"]
        step = self.steps.get(iid)
        if step is not None:
            step.drain_acked = True
        self.journal.append(EV_DRAIN_ACK, self.now, instance_id=iid,
                            order=data.get("order"), produced_at=produced_at,
                            lag_s=round(self.now - produced_at, 6))
        ri = self.insts.get(iid)
        if ri is not None:
            self._maybe_resolve_step(ri)

    def _on_stats_tick(self, payload: Dict[str, Any]) -> None:
        iid = payload["instance_id"]
        ri = self.insts.get(iid)
        if ri is None:
            return
        # A stopped (retired) process no longer emits periodic reports.
        if ri.state == STATE_RETIRED:
            return
        snapshot = ri.stats.to_dict()
        snapshot["measured_at"] = self.now
        self._worker_send(ri, "stats", {"instance_id": iid, "stats": snapshot},
                          produced_ts=self.now)
        if self.now + self.cfg.stats_interval_s <= self.cfg.hard_stop_s:
            self.schedule(self.now + self.cfg.stats_interval_s, "stats_tick", instance_id=iid)

    def _handle_stats(self, data: Dict[str, Any], produced_at: float) -> None:
        iid = data["instance_id"]
        ri = self.insts.get(iid)
        stats_dict = data.get("stats") or {}
        lag = self.now - produced_at
        if ri is not None and stats_dict:
            try:
                ri.stats = InstanceStats.from_dict(stats_dict)
            except Exception:
                pass
        self.journal.append(EV_STATS_REPORT, self.now, instance_id=iid,
                            produced_at=produced_at, lag_s=round(lag, 6),
                            late=lag > self.cfg.late_threshold_s,
                            stats=stats_dict)
        if ri is not None:
            self._maybe_resolve_step(ri)

    # --------------------------------------------------------------- step FSM
    def _on_start_step(self, payload: Dict[str, Any]) -> None:
        iid = payload["instance_id"]
        step = self.steps.get(iid)
        ri = self.insts.get(iid)
        if step is None or ri is None or step.status != STEP_PENDING:
            return
        step.status = STEP_DRAINING
        step.drain_started_at = self.now
        ri.state = STATE_DRAINING
        self.journal.append(EV_DRAIN_STARTED, self.now,
                            step_id=f"step-{step.order}", order=step.order,
                            instance_id=iid)
        self.schedule(self.now + self.cfg.drain_timeout_s, "drain_timeout", instance_id=iid)
        self._arm_step_faults(ri, step)
        # If every lane is already idle (no in-flight work), emit the ack now.
        self._maybe_send_drain_ack(ri)

    def _arm_step_faults(self, ri: RuntimeInstance, step: StepRuntime) -> None:
        for f in self.faults:
            if f.get("trigger") != "step_drain_started":
                continue
            if not ri.stats.role_matches(str(f.get("target", ""))):
                continue
            self.journal.append(EV_FAULT_SCHEDULED, self.now, fault=f)
            kind = f.get("kind")
            if kind == "disconnect":
                delay = float(f.get("delay_s", 0.0))
                self.schedule(self.now + delay, "apply_disconnect", fault=f)
                if f.get("duration_s") is not None:
                    self.schedule(self.now + delay + float(f["duration_s"]),
                                  "apply_reconnect", target=f.get("target"),
                                  reason=f.get("reason", "fault recovery"))
            if isinstance(f.get("pin_slow"), dict):
                self._inject_pinned_slow(ri, f["pin_slow"])

    def _inject_pinned_slow(self, ri: RuntimeInstance, pin: Dict[str, Any]) -> None:
        count = int(pin.get("count", 1))
        input_type = str(pin.get("type", "long_text"))
        mult_range = pin.get("multiplier", [8.0, 20.0])
        lo, hi = float(mult_range[0]), float(mult_range[1])
        lane = ri.lane(input_type)
        for k in range(count):
            self._pin_counter += 1
            rid = f"pin-slow-{ri.stats.instance_id}-{self._pin_counter:03d}"
            req = Request(request_id=rid, input_type=input_type, arrival_ts=self.now,
                          instance_id=ri.stats.instance_id, enqueued_ts=self.now,
                          slow=True, pinned=True, slow_mult=self.rng.uniform(lo, hi),
                          status="queued")
            self.requests[rid] = req
            lane.queue.append(req)
        self._pump(ri, input_type)

    def _on_drain_timeout(self, payload: Dict[str, Any]) -> None:
        iid = payload["instance_id"]
        step = self.steps.get(iid)
        ri = self.insts.get(iid)
        if step is None or ri is None or step.status in (STEP_COMMITTED, STEP_ROLLED_BACK, STEP_HELD):
            return
        missing: List[str] = []
        if not step.drain_acked:
            missing.append("drain_confirmation")
        outstanding = ri.outstanding()
        if outstanding:
            missing.append(f"inflight_results:{outstanding}")
        if not ri.connected:
            missing.append("connectivity")
        reason = ",".join(missing) or "deadline"
        step.status = STEP_HELD
        step.held_reason = reason
        ri.state = STATE_HELD
        self.journal.append(EV_RESULT_MISSING, self.now,
                            step_id=f"step-{step.order}", instance_id=iid,
                            missing=missing, reason=reason,
                            drain_started_at=step.drain_started_at,
                            deadline=self.now)
        self.journal.append(EV_STEP_HELD, self.now,
                            step_id=f"step-{step.order}", order=step.order,
                            instance_id=iid, reason=reason,
                            reversible=True,
                            reversal="uncordon (process alive) or restart+cold-start if committed")
        self._schedule_next_step(step)

    def _maybe_resolve_step(self, ri: RuntimeInstance) -> None:
        step = self.steps.get(ri.stats.instance_id)
        if step is None:
            return
        if step.status == STEP_DRAINING:
            self._try_commit(step)
        elif step.status == STEP_HELD:
            if step.drain_acked and ri.outstanding() == 0:
                self._try_commit(step)

    def _try_commit(self, step: StepRuntime) -> None:
        iid = step.instance_id
        ri = self.insts[iid]
        if not step.drain_acked:
            return
        if ri.outstanding() > 0:
            return
        checks = self._safety_check(f"commit-attempt:{iid}")
        if not all(c["feasible"] for c in checks):
            self.journal.append(EV_BREACH_DETECTED, self.now,
                                trigger=f"commit-attempt:{iid}", instance_id=iid,
                                checks=checks, action="commit_blocked; step stays reversible")
            self._safety_sweep(reason=f"commit-blocked:{iid}")
            return
        step.status = STEP_COMMITTED
        ri.state = STATE_RETIRED
        self.committed_order.append(iid)
        self.journal.append(EV_STEP_COMMITTED, self.now,
                            step_id=f"step-{step.order}", order=step.order,
                            instance_id=iid,
                            committed_order=list(self.committed_order),
                            capacity_checks=checks)
        self._schedule_next_step(step)
        self._safety_sweep(reason=f"commit:{iid}")

    def _schedule_next_step(self, completed: StepRuntime) -> None:
        for step in self.plan.steps:
            st = self.steps[step.instance_id]
            if st.status == STEP_PENDING:
                self.schedule(self.now + self.cfg.step_gap_s, "start_step",
                              instance_id=step.instance_id)
                return

    # ------------------------------------------------------------- connectivity
    def _on_apply_disconnect(self, payload: Dict[str, Any]) -> None:
        f = payload["fault"]
        ri = self._target_instance(str(f.get("target", "")))
        if ri is None:
            self.journal.append(EV_DISCONNECT, self.now, target=f.get("target"),
                                applied=False, reason=f.get("reason"))
            return
        ri.connected = False
        ri.disconnect_at = self.now
        self.journal.append(EV_DISCONNECT, self.now,
                            instance_id=ri.stats.instance_id, applied=True,
                            reason=f.get("reason", "connection lost (heartbeat)"),
                            buffered_messages=len(ri.outbox))
        self._safety_sweep(reason=f"disconnect:{ri.stats.instance_id}")

    def _on_apply_reconnect(self, payload: Dict[str, Any]) -> None:
        ri = self._target_instance(str(payload.get("target", "")))
        if ri is None:
            return
        ri.connected = True
        ri.reconnect_at = self.now
        self.journal.append(EV_RECONNECT, self.now,
                            instance_id=ri.stats.instance_id,
                            reason=payload.get("reason", "reconnected"),
                            flushed_messages=len(ri.outbox))
        # Flush the partition outbox as deliver events at the current logical time.
        for msg in list(ri.outbox):
            self.schedule(self.now, "deliver_message", message=msg, flushed=True)
        ri.outbox.clear()
        self._safety_sweep(reason=f"reconnect:{ri.stats.instance_id}")
        step = self.steps.get(ri.stats.instance_id)
        if step is not None and step.status == STEP_HELD:
            self._maybe_resolve_step(ri)

    # ------------------------------------------------------------- compensation
    def _safety_sweep(self, reason: str) -> bool:
        """Check the live constraint; compensate with LIFO rollbacks if violated.

        Returns True when the live fleet currently covers the demand.
        """
        checks = self._safety_check(f"sweep:{reason}")
        if all(c["feasible"] for c in checks):
            return True
        self.breaches.append({"at": self.now, "reason": reason, "checks": checks})
        self.journal.append(EV_BREACH_DETECTED, self.now, reason=reason, checks=checks,
                            action="lifo-rollback")
        while self.committed_order:
            iid = self.committed_order.pop()
            self._rollback_step(iid, reason=reason)
            checks = self._safety_check(f"after-rollback:{iid}")
            if all(c["feasible"] for c in checks):
                return True
        return False

    def rollback_step(self, instance_id: str, reason: str = "external-request") -> None:
        """Public API: reverse a committed (or held) retirement step."""
        step = self.steps.get(instance_id)
        if step is None:
            raise KeyError(f"未知下线步骤实例: {instance_id}")
        if step.status == STEP_ROLLED_BACK:
            return
        self._rollback_step(instance_id, reason)
        self._safety_sweep(reason=f"manual-rollback:{instance_id}")

    def _rollback_step(self, iid: str, reason: str) -> None:
        step = self.steps[iid]
        ri = self.insts[iid]
        was_committed = step.status == STEP_COMMITTED
        cost = ri.stats.cold_start.mean_seconds
        if cost <= 0:
            cost = ri.stats.cold_start.last_seconds or 0.0
        step.status = STEP_ROLLED_BACK
        step.held_reason = reason
        ri.state = STATE_ACTIVE
        ri.connected = True
        if iid not in self.rolled_back_order:
            self.rolled_back_order.append(iid)
        # Restarting the stopped process incurs the instance's own cold-start cost.
        if was_committed and cost > 0:
            ri.stats.cold_start.record(cost)
        self.journal.append(
            EV_COLD_START, self.now, instance_id=iid,
            cost_s=round(cost, 6), reason=f"rollback restart: {reason}",
            accumulated_cost_s=round(ri.stats.cold_start.accumulated_cost, 6))
        self.journal.append(
            EV_STEP_ROLLED_BACK, self.now,
            step_id=f"step-{step.order}", order=step.order, instance_id=iid,
            reason=reason, was_committed=was_committed,
            cold_start_cost_s=round(cost, 6),
            reversal="restart-process-and-reroute" if was_committed else "uncordon",
            state_after=STATE_ACTIVE)
