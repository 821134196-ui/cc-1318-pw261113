"""Domain model: fleet instances, measured statistics and the request distribution.

All types are plain dataclasses with JSON-safe ``to_dict`` / ``from_dict`` so the
same schema is used by the CLI input files, the event journal and the replay report.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Lifecycle states of a managed inference process
# ---------------------------------------------------------------------------
STATE_ACTIVE = "active"                # serving new traffic
STATE_DRAINING = "draining"            # cordoned: no new requests, queue draining
STATE_HELD = "held_checkpoint"         # reversible checkpoint: results missing
STATE_RETIRED = "retired"              # decommission committed (process stopped)
STATE_REACTIVATING = "reactivating"    # rollback/restart in progress

# Event / report lateness threshold used by the reconciler (seconds, logical time).
DEFAULT_LATE_THRESHOLD_S = 1.0


class FleetFormatError(ValueError):
    """Raised when a fleet / scenario document does not match the schema."""


def _as_float(value: Any, name: str, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise FleetFormatError(f"字段 {name} 必须是数字, 得到 {value!r}") from exc


def _as_str_dict(value: Any) -> Dict[str, str]:
    if not value:
        return {}
    if not isinstance(value, dict):
        raise FleetFormatError("tags 必须是对象")
    return {str(k): str(v) for k, v in value.items()}


@dataclass
class ColdStartStats:
    """An instance's *own accumulated* cold-start cost.

    ``total_seconds`` is the accumulated cold-start wall cost since the instance
    came into existence (the prompt's "自己积累的冷启动成本"). ``mean_seconds`` is
    the expected cost of a fresh cold start, i.e. the price of reversing a retirement
    by restarting the process.
    """

    count: int = 0
    total_seconds: float = 0.0
    last_seconds: Optional[float] = None

    @property
    def accumulated_cost(self) -> float:
        """Accumulated cold-start cost in seconds."""
        return float(self.total_seconds)

    @property
    def mean_seconds(self) -> float:
        """Mean cold-start duration in seconds; 0 when never observed."""
        return self.total_seconds / self.count if self.count > 0 else 0.0

    def record(self, seconds: float) -> None:
        self.count += 1
        self.total_seconds += max(0.0, float(seconds))
        self.last_seconds = float(seconds)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "count": self.count,
            "total_seconds": round(self.total_seconds, 6),
            "last_seconds": self.last_seconds,
            "mean_seconds": round(self.mean_seconds, 6),
            "accumulated_cost_seconds": round(self.accumulated_cost, 6),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ColdStartStats":
        if not data:
            return cls()
        count = int(data.get("count", 0) or 0)
        total = _as_float(data.get("total_seconds"), "cold_start.total_seconds")
        last = data.get("last_seconds")
        # Accept a shorthand that only gives the mean.
        if count == 0 and "mean_seconds" in data and data["mean_seconds"] is not None:
            mean = _as_float(data["mean_seconds"], "cold_start.mean_seconds")
            count = int(data.get("count", 1) or 1)
            total = mean * count
        return cls(count=count, total_seconds=total,
                   last_seconds=None if last is None else _as_float(last, "cold_start.last_seconds"))


@dataclass
class ThroughputStat:
    """Measured throughput of one instance for one input type.

    ``rps`` is the measured service capacity in requests/second derived from real
    execution records (``samples`` completions over ``window_seconds`` of busy
    execution, or an explicit measurement). ``confidence`` discounts the measurement
    when the sample set is small or the report is stale.
    """

    input_type: str
    rps: float = 0.0
    samples: int = 0
    mean_latency_s: float = 0.0
    p95_latency_s: float = 0.0
    window_seconds: float = 0.0
    confidence: float = 1.0

    def effective_rps(self) -> float:
        return max(0.0, float(self.rps)) * max(0.0, min(1.0, float(self.confidence)))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_type": self.input_type,
            "rps": round(self.rps, 6),
            "effective_rps": round(self.effective_rps(), 6),
            "samples": self.samples,
            "mean_latency_s": round(self.mean_latency_s, 9),
            "p95_latency_s": round(self.p95_latency_s, 9),
            "window_seconds": round(self.window_seconds, 6),
            "confidence": round(self.confidence, 4),
        }

    @classmethod
    def from_dict(cls, input_type: str, data: Dict[str, Any]) -> "ThroughputStat":
        if not isinstance(data, dict):
            raise FleetFormatError(f"throughput[{input_type}] 必须是对象")
        rps = _as_float(data.get("rps", data.get("throughput_rps", 0.0)),
                        f"throughput[{input_type}].rps")
        mean_lat = _as_float(data.get("mean_latency_s", data.get("latency_s", 0.0)),
                             f"throughput[{input_type}].mean_latency_s")
        # If only latency is given, derive a serial service rate.
        if rps <= 0.0 and mean_lat > 0.0:
            rps = 1.0 / mean_lat
        confidence = _as_float(data.get("confidence", 1.0),
                               f"throughput[{input_type}].confidence", default=1.0)
        return cls(
            input_type=input_type,
            rps=rps,
            samples=int(data.get("samples", 0) or 0),
            mean_latency_s=mean_lat,
            p95_latency_s=_as_float(data.get("p95_latency_s", 0.0),
                                     f"throughput[{input_type}].p95_latency_s"),
            window_seconds=_as_float(data.get("window_seconds", 0.0),
                                      f"throughput[{input_type}].window_seconds"),
            confidence=confidence if confidence > 0 else 0.0,
        )


@dataclass
class InstanceStats:
    """One inference process instance and everything the planner knows about it."""

    instance_id: str
    model: str = "small-local-model"
    version: str = "0.0.0"
    endpoint: Optional[str] = None
    age_days: float = 0.0
    role: Optional[str] = None
    tags: Dict[str, str] = field(default_factory=dict)
    cold_start: ColdStartStats = field(default_factory=ColdStartStats)
    throughput: Dict[str, ThroughputStat] = field(default_factory=dict)
    measured_at: Optional[float] = None

    def cap(self, input_type: str) -> float:
        stat = self.throughput.get(input_type)
        return stat.effective_rps() if stat is not None else 0.0

    def mean_service_time_s(self, input_type: str) -> float:
        stat = self.throughput.get(input_type)
        if stat is not None and stat.mean_latency_s > 0:
            return stat.mean_latency_s
        cap = self.cap(input_type)
        return 1.0 / cap if cap > 0 else 1.0

    def role_matches(self, target: str) -> bool:
        """Match a fault target like ``role:disconnect_target`` or a raw instance id."""
        if target.startswith("role:"):
            return self.role == target[len("role:"):] or self.tags.get("role") == target[len("role:"):]
        return self.instance_id == target

    def to_dict(self) -> Dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "model": self.model,
            "version": self.version,
            "endpoint": self.endpoint,
            "age_days": self.age_days,
            "role": self.role,
            "tags": self.tags,
            "cold_start": self.cold_start.to_dict(),
            "throughput": {t: s.to_dict() for t, s in sorted(self.throughput.items())},
            "measured_at": self.measured_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InstanceStats":
        if not isinstance(data, dict):
            raise FleetFormatError("instances[] 必须是对象")
        instance_id = data.get("instance_id", data.get("id"))
        if not instance_id:
            raise FleetFormatError("每个实例必须包含 instance_id")
        raw_throughput = data.get("throughput", {}) or {}
        if not isinstance(raw_throughput, dict):
            raise FleetFormatError(f"实例 {instance_id} 的 throughput 必须是对象")
        throughput = {
            str(t): ThroughputStat.from_dict(str(t), stat)
            for t, stat in raw_throughput.items()
        }
        tags = _as_str_dict(data.get("tags"))
        role = data.get("role") or tags.get("role")
        return cls(
            instance_id=str(instance_id),
            model=str(data.get("model", "small-local-model")),
            version=str(data.get("version", "0.0.0")),
            endpoint=data.get("endpoint"),
            age_days=_as_float(data.get("age_days", 0.0), f"instance {instance_id}.age_days"),
            role=str(role) if role else None,
            tags=tags,
            cold_start=ColdStartStats.from_dict(data.get("cold_start")),
            throughput=throughput,
            measured_at=data.get("measured_at"),
        )


@dataclass
class TrafficProfile:
    """The *original* request distribution that the surviving fleet must absorb.

    Either ``counts`` over ``window_seconds`` (an observed traffic window) or an
    explicit ``rates`` mapping in requests/second.
    """

    window_seconds: float = 60.0
    counts: Dict[str, float] = field(default_factory=dict)
    rates_override: Optional[Dict[str, float]] = None

    def rate_vector(self) -> Dict[str, float]:
        if self.rates_override is not None:
            return {str(t): max(0.0, _as_float(r, f"traffic.rates.{t}"))
                    for t, r in self.rates_override.items()}
        window = self.window_seconds if self.window_seconds > 0 else 1.0
        return {str(t): max(0.0, _as_float(c, f"traffic.counts.{t}")) / window
                for t, c in self.counts.items()}

    @property
    def types(self) -> List[str]:
        return sorted(self.rate_vector().keys())

    def mix(self) -> Dict[str, float]:
        rates = self.rate_vector()
        total = sum(rates.values())
        if total <= 0:
            return {t: 0.0 for t in rates}
        return {t: r / total for t, r in rates.items()}

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"window_seconds": self.window_seconds}
        if self.rates_override is not None:
            out["rates"] = {t: round(r, 6) for t, r in self.rates_override.items()}
        else:
            out["counts"] = {t: round(c, 6) for t, c in self.counts.items()}
        return out

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "TrafficProfile":
        if not data:
            return cls()
        rates = data.get("rates")
        counts = data.get("counts")
        return cls(
            window_seconds=_as_float(data.get("window_seconds", 60.0), "traffic.window_seconds",
                                     default=60.0),
            counts={str(k): v for k, v in (counts or {}).items()},
            rates_override={str(k): v for k, v in rates.items()} if rates else None,
        )


@dataclass
class FleetSpec:
    """A fleet plus the original traffic distribution and planner options."""

    traffic: TrafficProfile
    instances: List[InstanceStats]
    options: Dict[str, Any] = field(default_factory=dict)
    source: Optional[str] = None

    def instance(self, instance_id: str) -> Optional[InstanceStats]:
        for inst in self.instances:
            if inst.instance_id == instance_id:
                return inst
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "traffic": self.traffic.to_dict(),
            "instances": [i.to_dict() for i in self.instances],
            "plan_options": self.options,
        }


def fleet_from_dict(data: Dict[str, Any], source: Optional[str] = None) -> FleetSpec:
    if not isinstance(data, dict):
        raise FleetFormatError("舰队文档必须是 JSON 对象")
    raw_instances = data.get("instances")
    if not isinstance(raw_instances, list) or not raw_instances:
        raise FleetFormatError("fleet 文档需要非空的 instances 列表")
    instances = [InstanceStats.from_dict(item) for item in raw_instances]
    ids = [i.instance_id for i in instances]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise FleetFormatError(f"instance_id 重复: {dupes}")
    traffic = TrafficProfile.from_dict(data.get("traffic"))
    if not traffic.rate_vector():
        raise FleetFormatError("traffic 必须提供 counts 或 rates, 且至少一个类型为正")
    options = data.get("plan_options", {}) or {}
    if not isinstance(options, dict):
        raise FleetFormatError("plan_options 必须是对象")
    return FleetSpec(traffic=traffic, instances=instances, options=options, source=source)


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: str | Path, payload: Any, *, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=indent, sort_keys=False)
        fh.write("\n")
    return path


def load_fleet(path: str | Path) -> FleetSpec:
    path = Path(path)
    return fleet_from_dict(read_json(path), source=str(path))
