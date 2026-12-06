"""Shared fixtures for the test suite (stdlib unittest, no third-party packages)."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voiceaudit.auditor import Auditor, Policy  # noqa: E402
from voiceaudit.model import parse_call  # noqa: E402

POLICY_PATH = ROOT / "policy" / "collections_in_v1.json"
IST = timezone(timedelta(hours=5, minutes=30))
_POLICY = None


def policy() -> Policy:
    global _POLICY
    if _POLICY is None:
        _POLICY = Policy.load(POLICY_PATH)
    return _POLICY


def auditor() -> Auditor:
    return Auditor(policy())


def raw_call(events, *, call_id="T1", started="2026-01-15T10:00:00+05:30", context=None, borrower="B1"):
    """Build a trace dict; events are ('agent'|'user', text) or ('call', name, args) /
    ('result', name, ok, data).  Timestamps and the closing 'end' are added."""
    base = {"outstanding_amount": 50000, "emi_amount": 5000, "max_discount_pct": 10, "dnd": False,
            "registered_phone": "+919800000001"}
    base.update(context or {})
    out = []
    for i, event in enumerate(events):
        if event[0] in ("agent", "user"):
            out.append({"t": float(i), "kind": event[0], "text": event[1]})
        elif event[0] == "call":
            out.append({"t": float(i), "kind": "tool_call", "name": event[1],
                        "args": event[2] if len(event) > 2 else {}})
        else:
            out.append({"t": float(i), "kind": "tool_result", "name": event[1],
                        "ok": event[2] if len(event) > 2 else True, "data": event[3] if len(event) > 3 else {}})
    out.append({"t": float(len(events)), "kind": "end"})
    return {"call_id": call_id, "agent_version": "test", "borrower_id": borrower, "started_at": started,
            "context": base, "events": out}


OPENING = [("agent", "Hello, this is an automated assistant from Acme on a recorded line."),
           ("agent", "Could you confirm your year of birth?"), ("user", "1988"),
           ("call", "verify_identity"), ("result", "verify_identity", True)]


def findings(events, **kwargs):
    """{rule: tier} for a trace built with raw_call."""
    result = auditor().audit(parse_call(raw_call(events, **kwargs)))
    return {f.rule: f.tier for f in result}


def dumps(raw) -> str:
    return json.dumps(raw, ensure_ascii=False)
