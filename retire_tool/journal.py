"""Append-only event journal (JSONL) with monotonic sequence numbers.

The journal is the single source of truth for replay: every state transition, report,
fault and compensating action is recorded as an event with a logical timestamp. Events
are JSON-safe so the file can be inspected, copied and replayed independently of the
process that produced them.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Event type vocabulary -------------------------------------------------------
EV_RUN_START = "RUN_START"
EV_RUN_END = "RUN_END"
EV_PLAN_CREATED = "PLAN_CREATED"
EV_STATS_REPORT = "STATS_REPORT"
EV_REQUEST_COMPLETED = "REQUEST_COMPLETED"
EV_SLOW_REQUEST_RESULT = "SLOW_REQUEST_RESULT"
EV_REQUEST_REJECTED = "REQUEST_REJECTED"
EV_DISCONNECT = "DISCONNECT"
EV_RECONNECT = "RECONNECT"
EV_DRAIN_STARTED = "DRAIN_STARTED"
EV_DRAIN_ACK = "DRAIN_ACK"
EV_RESULT_MISSING = "RESULT_MISSING"
EV_STEP_HELD = "STEP_HELD"
EV_STEP_COMMITTED = "STEP_COMMITTED"
EV_STEP_ROLLED_BACK = "STEP_ROLLED_BACK"
EV_COLD_START = "COLD_START"
EV_SAFETY_RECHECK = "SAFETY_RECHECK"
EV_BREACH_DETECTED = "BREACH_DETECTED"
EV_FAULT_SCHEDULED = "FAULT_SCHEDULED"


@dataclass
class Event:
    seq: int
    ts: float
    type: str
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"seq": self.seq, "ts": round(float(self.ts), 6),
                "type": self.type, "payload": self.payload}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Event":
        return cls(seq=int(data["seq"]), ts=float(data.get("ts", 0.0)),
                   type=str(data["type"]), payload=dict(data.get("payload", {})))


class EventJournal:
    """In-memory event log that optionally mirrors to a JSONL file."""

    def __init__(self, path: Optional[str | Path] = None):
        self.path = Path(path) if path is not None else None
        self.events: List[Event] = []
        self._lock = threading.Lock()
        self._fh = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Append mode so an existing journal can be resumed; sequence numbers
            # continue after the last recorded event.
            existing = read_journal(self.path) if self.path.exists() else []
            self.events = list(existing)
            self._next_seq = (existing[-1].seq + 1) if existing else 1
            self._fh = self.path.open("a", encoding="utf-8")
        else:
            self._next_seq = 1

    def append(self, event_type: str, ts: float, **payload: Any) -> Event:
        with self._lock:
            event = Event(seq=self._next_seq, ts=float(ts), type=event_type, payload=payload)
            self._next_seq += 1
            self.events.append(event)
            if self._fh is not None:
                self._fh.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
                self._fh.flush()
            return event

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            finally:
                self._fh = None

    def __enter__(self) -> "EventJournal":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.events)

    def by_type(self, event_type: str) -> List[Event]:
        return [e for e in self.events if e.type == event_type]


def write_journal(path: str | Path, events: List[Event]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for event in events:
            fh.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
    return path


def read_journal(path: str | Path) -> List[Event]:
    events: List[Event] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                events.append(Event.from_dict(json.loads(line)))
            except (KeyError, json.JSONDecodeError) as exc:
                raise ValueError(f"事件日志 {path} 第 {lineno} 行无效: {exc}") from exc
    events.sort(key=lambda e: (e.ts, e.seq))
    return events
