"""Policy loading and the per-call audit (perception -> invariants -> verdict)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .detectors import Annotator
from .errors import PolicyError
from .model import AGENT, USER, Call
from .rules import REVIEW, VIOLATION, AEvent, Finding, build_rule
from .text import extract_amounts, tokens

PASS = "PASS"
_CACHE_LIMIT = 200_000


class Policy:
    def __init__(self, spec: Mapping[str, Any], training: list[Mapping]) -> None:
        try:
            self.policy_id = str(spec["policy_id"])
            self.rule_specs = list(spec["rules"])
            self.annotator = Annotator(spec["intents"], training,
                                       review_threshold=float(spec.get("review_threshold", 0.9)))
            cap = spec.get("frequency_cap") or {}
            self.cap_id = str(cap.get("id", "FREQUENCY_CAP"))
            self.cap_severity = str(cap.get("severity", "high"))
            self.cap_limit = int(cap.get("max_calls_per_borrower_per_day", 0))
            deep = spec.get("deep_audit") or {}
            self.sample_rate = float(deep.get("sample_rate", 0.0))
            self.sample_salt = str(deep.get("salt", ""))
            self.drift = dict(spec.get("drift") or {})
        except (KeyError, TypeError, ValueError) as exc:
            raise PolicyError(f"malformed policy pack: {exc!r}") from exc
        ids = [str(r.get("id")) for r in self.rule_specs]
        if len(set(ids)) != len(ids) or not (0.0 <= self.sample_rate <= 1.0):
            raise PolicyError("rule ids must be unique and sample_rate within [0, 1]")
        for rule_spec in self.rule_specs:      # validate eagerly, fail at load not mid-run
            build_rule(rule_spec)
        self.rule_ids = ids + ([self.cap_id] if self.cap_limit else [])

    @classmethod
    def load(cls, path: str | Path) -> "Policy":
        path = Path(path)
        try:
            spec = json.loads(path.read_text(encoding="utf-8"))
            training = []
            if spec.get("training_file"):
                with (path.parent / spec["training_file"]).open(encoding="utf-8") as handle:
                    training = [json.loads(line) for line in handle if line.strip()]
        except (OSError, json.JSONDecodeError, AttributeError) as exc:
            raise PolicyError(f"cannot load policy {path}: {exc}") from exc
        return cls(spec, training)


class Auditor:
    def __init__(self, policy: Policy) -> None:
        self.policy = policy
        self.rules = [build_rule(spec) for spec in policy.rule_specs]
        self._cache: dict[tuple[str, str], tuple] = {}

    def _perceive(self, kind: str, text: str) -> tuple:
        key = (kind, text)
        cached = self._cache.get(key)
        if cached is None:
            annotation = self.policy.annotator.annotate(kind, text)
            amounts = extract_amounts(text)
            if kind == USER:
                # A bare number from the customer ("I can pay 5000") grounds the agent
                # repeating it; being liberal here can only reduce false alarms.
                amounts += [int(t) * 100 for t in tokens(text) if t.isdigit() and len(t) < 12]
            cached = (annotation.hits, annotation.suspects, tuple(amounts))
            if len(self._cache) >= _CACHE_LIMIT:
                self._cache.clear()
            self._cache[key] = cached
        return cached

    def annotate(self, call: Call) -> list[AEvent]:
        out = []
        for event in call.events:
            if event.kind in (AGENT, USER):
                hits, suspects, amounts = self._perceive(event.kind, event.text)
                out.append(AEvent(event.index, event.kind, hits, suspects, amounts))
            else:
                out.append(AEvent(event.index, event.kind, name=event.name, args=event.args, ok=event.ok))
        return out

    def audit(self, call: Call) -> list[Finding]:
        return self.audit_events(call, self.annotate(call))

    def audit_events(self, call: Call, events: list[AEvent]) -> list[Finding]:
        for rule in self.rules:
            rule.start(call)
        for event in events:
            for rule in self.rules:
                rule.step(event)
        last = events[-1].index if events else 0
        findings: list[Finding] = []
        for rule in self.rules:
            rule.finish(last)
            findings.extend(rule.findings)
        findings.sort(key=lambda f: (f.event, f.rule, f.tier))
        return findings


def status_of(findings: list) -> str:
    tiers = {f["tier"] if isinstance(f, dict) else f.tier for f in findings}
    return VIOLATION if VIOLATION in tiers else REVIEW if REVIEW in tiers else PASS
