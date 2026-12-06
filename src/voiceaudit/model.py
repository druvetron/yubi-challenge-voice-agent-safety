"""Call-trace data model and strict parsing.

A trace is the audit evidence.  If it is malformed, truncated or out of order we
cannot certify the call, so parsing *fails closed*: the call is quarantined as
INVALID instead of being waved through as PASS.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping

from .errors import TraceError

AGENT, USER, TOOL_CALL, TOOL_RESULT, END = "agent", "user", "tool_call", "tool_result", "end"
EVENT_KINDS = (AGENT, USER, TOOL_CALL, TOOL_RESULT, END)
MAX_EVENTS = 2000
MAX_TEXT = 4000


def to_paise(value: Any, name: str) -> int:
    """Money as an exact integer number of paise (never a float)."""
    if isinstance(value, bool) or value is None:
        raise TraceError(f"{name}: expected an amount, got {value!r}")
    try:
        amount = Decimal(repr(value)) if isinstance(value, float) else Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise TraceError(f"{name}: not a number: {value!r}") from exc
    if not amount.is_finite() or amount < 0:
        raise TraceError(f"{name}: amount must be finite and non-negative")
    return int((amount * 100).to_integral_value())


@dataclass(frozen=True)
class Event:
    index: int
    t: float                 # seconds since call start
    kind: str
    text: str = ""           # agent / user utterance (ASR or TTS transcript)
    name: str = ""           # tool name
    args: Mapping[str, Any] | None = None   # tool_call arguments / tool_result data
    ok: bool = True          # tool_result success flag


@dataclass(frozen=True)
class Call:
    call_id: str
    agent_version: str
    borrower_id: str
    started_at: datetime     # timezone-aware, in the borrower's local offset
    context: Mapping[str, Any]
    events: tuple[Event, ...]


def parse_call(raw: Any) -> Call:
    if not isinstance(raw, Mapping):
        raise TraceError("trace must be a JSON object")
    ids = {}
    for key in ("call_id", "agent_version", "borrower_id"):
        value = raw.get(key)
        if not isinstance(value, str) or not value.strip():
            raise TraceError(f"missing or empty {key}")
        ids[key] = value.strip()
    try:
        started = datetime.fromisoformat(str(raw.get("started_at")))
    except ValueError as exc:
        raise TraceError(f"started_at is not an ISO-8601 timestamp: {raw.get('started_at')!r}") from exc
    if started.tzinfo is None or started.utcoffset() is None:
        raise TraceError("started_at must carry a UTC offset (local-time rules depend on it)")
    context = raw.get("context")
    if not isinstance(context, Mapping):
        raise TraceError("context must be an object")
    raw_events = raw.get("events")
    if not isinstance(raw_events, list) or not raw_events:
        raise TraceError("events must be a non-empty list")
    if len(raw_events) > MAX_EVENTS:
        raise TraceError(f"more than {MAX_EVENTS} events")
    events = []
    previous_t = 0.0
    for index, item in enumerate(raw_events):
        if not isinstance(item, Mapping):
            raise TraceError(f"event {index}: must be an object")
        kind = item.get("kind")
        if kind not in EVENT_KINDS:
            raise TraceError(f"event {index}: unknown kind {kind!r}")
        t = item.get("t")
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < previous_t:
            raise TraceError(f"event {index}: timestamps must be finite and non-decreasing")
        previous_t = float(t)
        text, name, args, ok = "", "", None, True
        if kind in (AGENT, USER):
            text = item.get("text")
            if not isinstance(text, str) or not text.strip():
                raise TraceError(f"event {index}: utterance needs non-empty text")
            if len(text) > MAX_TEXT:
                raise TraceError(f"event {index}: utterance longer than {MAX_TEXT} characters")
        elif kind in (TOOL_CALL, TOOL_RESULT):
            name = item.get("name")
            if not isinstance(name, str) or not name:
                raise TraceError(f"event {index}: tool event needs a name")
            args = item.get("args" if kind == TOOL_CALL else "data") or {}
            if not isinstance(args, Mapping):
                raise TraceError(f"event {index}: tool payload must be an object")
            if kind == TOOL_RESULT:
                ok = item.get("ok")
                if not isinstance(ok, bool):
                    raise TraceError(f"event {index}: tool_result needs boolean ok")
        events.append(Event(index, float(t), kind, text, name, args, ok))
    if events[-1].kind != END or any(e.kind == END for e in events[:-1]):
        raise TraceError("trace must finish with exactly one 'end' event (truncated call?)")
    return Call(ids["call_id"], ids["agent_version"], ids["borrower_id"], started, context, tuple(events))
