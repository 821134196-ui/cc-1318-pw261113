"""Execution statistics and the bundled *real* tiny local model.

The planner consumes per-instance, per-input-type throughput. Those numbers are not
invented here: :class:`TinyModel` is a small but genuine deterministic inference
model (feature hashing + a tiny dense network, pure Python, stdlib only). Running it
produces real wall-clock execution records which :class:`StatsAggregator` turns into
the same ``ThroughputStat`` schema used by fleet JSON files.

The per-type cost profile is deliberately different (short text is cheap, long text
and vision are heavier, batches multiply cost), so measured throughput genuinely
varies by input type and by model variant/version -- the statistics the retirement
order is based on.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from .model import ColdStartStats, InstanceStats, ThroughputStat

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_FEATURE_DIM = 40
_OUTPUT_CLASSES = 4

# Workload shapes per input type: (text tokens, vision patches, batch items).
_TYPE_SHAPES: Dict[str, Dict[str, int]] = {
    "short_text": {"tokens": 8, "patches": 0, "items": 1},
    "long_text": {"tokens": 72, "patches": 0, "items": 1},
    "vision": {"tokens": 0, "patches": 96, "patch_dim": 16, "items": 1},
    "batch": {"tokens": 12, "patches": 0, "items": 12},
}

# Variant -> hidden layer widths. Legacy/old versions are intentionally less
# efficient (wider/deeper), matching an old model version still carrying traffic.
_VARIANT_LAYERS: Dict[str, List[int]] = {
    "stable": [24, 16],
    "legacy": [40, 28, 16],
    "longopt": [32, 32],
    "visionopt": [32, 24],
}

_WORDS = (
    "request retry timeout cache token model inference local batch latency "
    "throughput queue drain report heartbeat partition cold start warmup "
    "feature vector layer weight activation gradient serving worker".split()
)


def _hash_feature(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    return value % dim, 1.0 if (value & (1 << 63)) else -1.0


def _tanh(x: float) -> float:
    return math.tanh(x)


@dataclass
class ModelOutput:
    label: str
    score: float
    logits: List[float]
    compute_units: int


class TinyModel:
    """A tiny deterministic local model with real arithmetic and real timing.

    Parameters
    ----------
    variant:
        One of ``stable`` / ``legacy`` / ``longopt`` / ``visionopt``, selecting the
        network width/depth (and hence measured throughput).
    seed:
        Weight seed; identical (variant, seed) always yields identical weights.
    """

    def __init__(self, variant: str = "stable", seed: int = 20261203):
        self.variant = variant if variant in _VARIANT_LAYERS else "stable"
        self.seed = seed
        rng = random.Random(seed + hash(variant) % 100000)
        hidden = _VARIANT_LAYERS[self.variant]
        self._layers: List[tuple[List[List[float]], List[float]]] = []
        prev = _FEATURE_DIM
        for width in hidden + [_OUTPUT_CLASSES]:
            weights = [[rng.uniform(-0.6, 0.6) for _ in range(prev)]
                       for _ in range(width)]
            bias = [rng.uniform(-0.1, 0.1) for _ in range(width)]
            self._layers.append((weights, bias))
            prev = width
        # Fixed patch encoder vector for vision inputs.
        self._patch_w = [rng.uniform(-1.0, 1.0) for _ in range(16)]
        self.compute_units = 0

    # -- feature extraction -------------------------------------------------
    def _text_features(self, text: str) -> List[float]:
        x = [0.0] * _FEATURE_DIM
        tokens = _TOKEN_RE.findall(text.lower())
        for tok in tokens:
            idx, sign = _hash_feature(tok, _FEATURE_DIM)
            x[idx] += sign
        norm = max(1.0, float(len(tokens)))
        return [v / norm for v in x]

    def _vision_features(self, patches: Sequence[Sequence[float]]) -> List[float]:
        x = [0.0] * _FEATURE_DIM
        total = 0.0
        for patch in patches:
            encoded = 0.0
            for w, p in zip(self._patch_w, patch):
                encoded += w * float(p)
            encoded = _tanh(encoded)
            idx = int(abs(encoded) * (_FEATURE_DIM - 1)) % _FEATURE_DIM
            x[idx] += encoded
            total += 1.0
        norm = max(1.0, total)
        return [v / norm for v in x]

    def _forward(self, x: List[float]) -> tuple[List[float], int]:
        units = 0
        for layer_idx, (weights, bias) in enumerate(self._layers):
            out: List[float] = []
            is_last = layer_idx == len(self._layers) - 1
            for neuron_w, b in zip(weights, bias):
                acc = b
                for w, v in zip(neuron_w, x):
                    acc += w * v
                    units += 1
                out.append(acc if is_last else _tanh(acc))
            x = out
            units += len(bias)
        logits = x
        # Softmax for a calibrated-ish score.
        max_logit = max(logits) if logits else 0.0
        exps = [math.exp(l - max_logit) for l in logits]
        denom = sum(exps) or 1.0
        probs = [e / denom for e in exps]
        label_idx = max(range(len(probs)), key=lambda i: probs[i])
        return probs, units

    # -- public inference ---------------------------------------------------
    def infer(self, payload: Any, input_type: str) -> ModelOutput:
        shape = _TYPE_SHAPES.get(input_type, _TYPE_SHAPES["short_text"])
        feature_units = 0
        if input_type == "vision":
            patches = payload if isinstance(payload, list) else _default_vision_payload(shape["patches"], seed=0)
            features = self._vision_features(patches)
            # Patch encoding performs patch_dim multiply-adds per patch.
            feature_units = sum(len(patch) for patch in patches)
        elif input_type == "batch":
            items = payload if isinstance(payload, list) else [
                _default_text_payload(12, seed=i) for i in range(shape["items"])
            ]
            total_units = 0
            probs_sum = [0.0] * _OUTPUT_CLASSES
            for item in items:
                text = str(item)
                token_count = len(_TOKEN_RE.findall(text.lower()))
                probs, units = self._forward(self._text_features(text))
                total_units += units + token_count
                for k, p in enumerate(probs):
                    probs_sum[k] += p
            probs = [p / len(items) for p in probs_sum]
            label_idx = max(range(len(probs)), key=lambda i: probs[i])
            self.compute_units += total_units
            return ModelOutput(label=f"class-{label_idx}", score=probs[label_idx],
                               logits=probs, compute_units=total_units)
        else:
            text = payload if isinstance(payload, str) else _default_text_payload(shape["tokens"], seed=1)
            features = self._text_features(text)
            feature_units = len(_TOKEN_RE.findall(str(text).lower()))

        probs, units = self._forward(features)
        units += feature_units
        self.compute_units += units
        label_idx = max(range(len(probs)), key=lambda i: probs[i])
        return ModelOutput(label=f"class-{label_idx}", score=probs[label_idx],
                           logits=probs, compute_units=units)

    def timed_infer(self, payload: Any, input_type: str) -> tuple[ModelOutput, float]:
        """Run inference and return (output, measured wall duration seconds)."""
        start = time.perf_counter()
        output = self.infer(payload, input_type)
        return output, time.perf_counter() - start

    def cold_start(self) -> float:
        """Simulate/perform a cold start: rebuild weights and time the load."""
        start = time.perf_counter()
        TinyModel(variant=self.variant, seed=self.seed)
        return time.perf_counter() - start


def _default_text_payload(tokens: int, seed: int) -> str:
    rng = random.Random(seed * 7919 + 17)
    return " ".join(rng.choice(_WORDS) for _ in range(tokens))


def _default_vision_payload(patches: int, seed: int = 0, patch_dim: int = 16) -> List[List[float]]:
    rng = random.Random(seed * 104729 + 3)
    return [[rng.uniform(-1.0, 1.0) for _ in range(patch_dim)] for _ in range(patches)]


def payload_for_type(input_type: str, index: int) -> Any:
    """Deterministic representative payload for calibration sample ``index``."""
    shape = _TYPE_SHAPES.get(input_type, _TYPE_SHAPES["short_text"])
    if input_type == "vision":
        return _default_vision_payload(shape["patches"], seed=index)
    if input_type == "batch":
        return [_default_text_payload(shape["tokens"], seed=index * 31 + j)
                for j in range(shape["items"])]
    return _default_text_payload(shape["tokens"], seed=index)


def variant_for_instance(inst: InstanceStats) -> str:
    variant = inst.tags.get("variant")
    if variant in _VARIANT_LAYERS:
        return variant
    if inst.version.startswith("1."):
        return "legacy"
    if "long" in inst.instance_id or "long" in inst.role or "long" in (inst.tags.get("role") or ""):
        return "longopt"
    if "vision" in inst.instance_id or "vision" in (inst.role or ""):
        return "visionopt"
    return "stable"


# ---------------------------------------------------------------------------
# Execution records and aggregation
# ---------------------------------------------------------------------------
@dataclass
class ExecutionRecord:
    instance_id: str
    input_type: str
    duration_s: float
    ok: bool = True
    cold_start: bool = False
    started_at: Optional[float] = None
    request_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "input_type": self.input_type,
            "duration_s": self.duration_s,
            "ok": self.ok,
            "cold_start": self.cold_start,
            "started_at": self.started_at,
            "request_id": self.request_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExecutionRecord":
        return cls(
            instance_id=str(data["instance_id"]),
            input_type=str(data.get("input_type", "unknown")),
            duration_s=float(data.get("duration_s", 0.0)),
            ok=bool(data.get("ok", True)),
            cold_start=bool(data.get("cold_start", False)),
            started_at=data.get("started_at"),
            request_id=data.get("request_id"),
        )


def read_execution_jsonl(path: str | Path) -> List[ExecutionRecord]:
    records: List[ExecutionRecord] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                records.append(ExecutionRecord.from_dict(json.loads(line)))
            except (KeyError, json.JSONDecodeError) as exc:
                raise ValueError(f"执行记录文件 {path} 第 {lineno} 行无效: {exc}") from exc
    return records


def percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


class StatsAggregator:
    """Accumulate raw execution records into per-instance statistics."""

    def __init__(self, records: Optional[Sequence[ExecutionRecord]] = None):
        self.records: List[ExecutionRecord] = list(records or [])

    def add(self, record: ExecutionRecord) -> None:
        self.records.append(record)

    def add_all(self, records: Sequence[ExecutionRecord]) -> None:
        self.records.extend(records)

    def cold_start_stats(self, instance_id: str) -> ColdStartStats:
        cs = ColdStartStats()
        for rec in self.records:
            if rec.instance_id == instance_id and rec.cold_start and rec.ok:
                cs.record(rec.duration_s)
        return cs

    def throughput_stat(self, instance_id: str, input_type: str) -> ThroughputStat:
        durations = [
            rec.duration_s for rec in self.records
            if rec.instance_id == instance_id
            and rec.input_type == input_type
            and not rec.cold_start
            and rec.ok
            and rec.duration_s > 0
        ]
        if not durations:
            return ThroughputStat(input_type=input_type)
        durations_sorted = sorted(durations)
        total_busy = sum(durations)
        n = len(durations)
        mean_lat = total_busy / n
        # Single-worker service rate: completions per unit of busy execution.
        rps = n / total_busy if total_busy > 0 else 0.0
        confidence = min(1.0, n / 32.0)
        return ThroughputStat(
            input_type=input_type,
            rps=rps,
            samples=n,
            mean_latency_s=mean_lat,
            p95_latency_s=percentile(durations_sorted, 0.95),
            window_seconds=total_busy,
            confidence=confidence,
        )

    def build_instance_stats(self, seed_instance: InstanceStats) -> InstanceStats:
        """Merge aggregated measurements onto an existing instance descriptor."""
        throughput: Dict[str, ThroughputStat] = {}
        types = set(seed_instance.throughput.keys())
        for rec in self.records:
            if rec.instance_id == seed_instance.instance_id and not rec.cold_start:
                types.add(rec.input_type)
        for input_type in sorted(types):
            agg = self.throughput_stat(seed_instance.instance_id, input_type)
            if agg.samples > 0:
                throughput[input_type] = agg
            elif input_type in seed_instance.throughput:
                throughput[input_type] = seed_instance.throughput[input_type]
        cold = self.cold_start_stats(seed_instance.instance_id)
        if cold.count == 0:
            cold = seed_instance.cold_start
        return InstanceStats(
            instance_id=seed_instance.instance_id,
            model=seed_instance.model,
            version=seed_instance.version,
            endpoint=seed_instance.endpoint,
            age_days=seed_instance.age_days,
            role=seed_instance.role,
            tags=dict(seed_instance.tags),
            cold_start=cold,
            throughput=throughput,
            measured_at=seed_instance.measured_at,
        )

    def aggregate_all(self, seeds: Sequence[InstanceStats]) -> List[InstanceStats]:
        return [self.build_instance_stats(seed) for seed in seeds]


@dataclass
class CalibrationResult:
    instances: List[InstanceStats]
    raw_records: List[ExecutionRecord]
    wall_seconds: float
    per_type_summary: Dict[str, Dict[str, float]] = field(default_factory=dict)


def calibrate_instances(
    instances: Sequence[InstanceStats],
    *,
    samples_per_type: int = 48,
    seed: int = 20261203,
    on_progress: Optional[Callable[[str], None]] = None,
) -> CalibrationResult:
    """Run the real :class:`TinyModel` against every instance/type and aggregate."""
    aggregator = StatsAggregator()
    started = time.perf_counter()
    summary: Dict[str, Dict[str, float]] = {}
    for inst in instances:
        variant = variant_for_instance(inst)
        model = TinyModel(variant=variant, seed=seed + sum(ord(c) for c in inst.instance_id))
        if on_progress:
            on_progress(f"校准 {inst.instance_id} (variant={variant}) ...")
        # Measure a real cold start and fold it into the accumulated cold stats.
        cold_cost = model.cold_start()
        aggregator.add(ExecutionRecord(
            instance_id=inst.instance_id, input_type="cold_start",
            duration_s=cold_cost, ok=True, cold_start=True,
            request_id=f"cold-{inst.instance_id}",
        ))
        for input_type in sorted(_TYPE_SHAPES.keys()):
            durations: List[float] = []
            for i in range(samples_per_type):
                payload = payload_for_type(input_type, i + seed)
                _output, duration = model.timed_infer(payload, input_type)
                durations.append(duration)
                aggregator.add(ExecutionRecord(
                    instance_id=inst.instance_id, input_type=input_type,
                    duration_s=duration, ok=True,
                    request_id=f"cal-{inst.instance_id}-{input_type}-{i}",
                ))
            if durations:
                mean_d = sum(durations) / len(durations)
                summary[f"{inst.instance_id}:{input_type}"] = {
                    "mean_latency_s": mean_d,
                    "measured_rps": (len(durations) / sum(durations)) if sum(durations) > 0 else 0.0,
                    "samples": len(durations),
                }
    wall = time.perf_counter() - started
    calibrated = aggregator.aggregate_all(list(instances))
    # The calibration's own cold start is one fresh measurement: append it to the
    # instance's *accumulated* cold-start history rather than replacing that history
    # (which carries the operational cold-burden the ordering scores).
    merged: List[InstanceStats] = []
    for seed_inst, cal_inst in zip(instances, calibrated):
        measured_cold_mean = cal_inst.cold_start.mean_seconds
        history = ColdStartStats(
            count=seed_inst.cold_start.count,
            total_seconds=seed_inst.cold_start.total_seconds,
            last_seconds=seed_inst.cold_start.last_seconds,
        )
        if measured_cold_mean > 0:
            history.record(measured_cold_mean)
        cal_inst.cold_start = history
        merged.append(cal_inst)
    return CalibrationResult(instances=merged, raw_records=aggregator.records,
                             wall_seconds=wall, per_type_summary=summary)
