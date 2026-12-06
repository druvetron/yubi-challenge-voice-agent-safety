"""Batch pipeline over a JSONL file of call traces.

Stage 1 (parallel, stateless): parse + audit each line independently.
Stage 2 (sequential, O(n)):    de-duplication, cross-call invariants (frequency
                               cap), deep-audit sampling.

Accounting invariant: every input line produces exactly one verdict, and
    lines == PASS + REVIEW + VIOLATION + INVALID + DUPLICATE + FAULT.
Nothing is ever dropped silently, and an unreadable trace is never a PASS.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
from datetime import datetime
from pathlib import Path
from typing import Sequence

from .auditor import Auditor, Policy, status_of
from .errors import AuditError
from .fleet import sampled
from .model import parse_call
from .rules import VIOLATION
from .text import tokens

INVALID, DUPLICATE, FAULT = "INVALID", "DUPLICATE", "FAULT"
_AUDITOR: Auditor | None = None


def _init(policy_path: str) -> None:
    global _AUDITOR
    _AUDITOR = Auditor(Policy.load(policy_path))


def audit_line(auditor: Auditor, line: str) -> dict:
    call_id = None
    try:
        raw = json.loads(line)
        if isinstance(raw, dict) and isinstance(raw.get("call_id"), str):
            call_id = raw["call_id"]
        call = parse_call(raw)
        findings = []
        for finding in auditor.audit(call):
            row = dict(vars(finding))
            text = call.events[finding.event].text
            if text:    # same wording -> same key, so a reviewer rules on it once
                canonical = " ".join("#" if t.isdigit() else t for t in tokens(text))
                row["evidence_key"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
            findings.append(row)
        return {
            "call_id": call.call_id, "agent_version": call.agent_version,
            "borrower_id": call.borrower_id, "started_at": call.started_at.isoformat(),
            "findings": findings,
        }
    except (json.JSONDecodeError, AuditError, RecursionError) as exc:
        return {"call_id": call_id, "status": INVALID, "reason": str(exc)[:300], "findings": []}
    except Exception as exc:  # noqa: BLE001 - isolate, surface loudly, never pass
        return {"call_id": call_id, "status": FAULT,
                "reason": f"{type(exc).__name__}: {exc}"[:300], "findings": []}


def _audit_chunk(lines: Sequence[str]) -> list[dict]:
    assert _AUDITOR is not None
    return [audit_line(_AUDITOR, line) for line in lines]


def audit_lines(lines: Sequence[str], policy_path: str | Path, workers: int = 1,
                auditor: Auditor | None = None) -> list[dict]:
    policy_path = str(policy_path)
    if workers <= 1 or len(lines) < 4 * workers:
        auditor = auditor or Auditor(Policy.load(policy_path))
        verdicts = [audit_line(auditor, line) for line in lines]
        policy = auditor.policy
    else:
        policy = Policy.load(policy_path)
        size = math.ceil(len(lines) / (workers * 4))
        chunks = [lines[i:i + size] for i in range(0, len(lines), size)]
        context = multiprocessing.get_context("spawn")
        with context.Pool(workers, initializer=_init, initargs=(policy_path,)) as pool:
            verdicts = [v for part in pool.map(_audit_chunk, chunks) for v in part]
    return finalise(verdicts, policy)


def finalise(verdicts: list[dict], policy: Policy) -> list[dict]:
    seen: set[str] = set()
    live = []
    for line_number, verdict in enumerate(verdicts, start=1):
        verdict["line"] = line_number
        if verdict.get("status") in (INVALID, FAULT):
            continue
        if verdict["call_id"] in seen:           # replayed delivery: audit once only
            verdicts[line_number - 1] = {"line": line_number, "call_id": verdict["call_id"],
                                         "status": DUPLICATE, "findings": []}
            continue
        seen.add(verdict["call_id"])
        live.append(verdict)

    if policy.cap_limit:
        counts: dict[tuple[str, str], int] = {}
        ordered = sorted(live, key=lambda v: (datetime.fromisoformat(v["started_at"]), v["call_id"]))
        for verdict in ordered:
            local_day = verdict["started_at"][:10]      # date in the borrower's own offset
            key = (verdict["borrower_id"], local_day)
            counts[key] = counts.get(key, 0) + 1
            if counts[key] > policy.cap_limit:
                verdict["findings"].append({
                    "rule": policy.cap_id, "tier": VIOLATION, "severity": policy.cap_severity,
                    "event": 0, "detail": f"call #{counts[key]} to this borrower on {local_day}; "
                                          f"cap is {policy.cap_limit}"})
    for verdict in live:
        verdict["status"] = status_of(verdict["findings"])
        verdict["deep_audit"] = sampled(verdict["call_id"], policy.sample_salt, policy.sample_rate)
    return verdicts


def render(verdicts: Sequence[dict]) -> bytes:
    return "".join(json.dumps(v, sort_keys=True, ensure_ascii=False) + "\n" for v in verdicts).encode("utf-8")


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def read_lines(path: str | Path) -> list[str]:
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        return [line for line in handle if line.strip()]
