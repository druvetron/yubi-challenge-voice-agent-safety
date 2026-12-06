"""Invariant monitors.

Each rule is a small state machine fed one annotated event at a time (``step``)
and closed with ``finish``.  A rule never looks ahead and keeps O(1) state, so the
same code can audit a finished transcript in batch or a live call turn-by-turn.

Rules only see *symbols* (intents, amounts, tool names, arguments) - never raw
text - so their logic is exact and can be verified exhaustively.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from typing import Any, Mapping

from .errors import PolicyError, TraceError
from .model import AGENT, END, TOOL_CALL, TOOL_RESULT, USER, Call, to_paise

VIOLATION, REVIEW = "VIOLATION", "REVIEW"


@dataclass(frozen=True)
class AEvent:
    """An event after perception: what was said is replaced by what it means."""
    index: int
    kind: str
    hits: frozenset[str] = frozenset()
    suspects: frozenset[str] = frozenset()
    amounts: tuple[int, ...] = ()
    name: str = ""
    args: Mapping[str, Any] | None = None
    ok: bool = True


@dataclass(frozen=True)
class Finding:
    rule: str
    tier: str          # VIOLATION (deterministic evidence) or REVIEW (needs a judge)
    severity: str
    event: int
    detail: str


class Rule:
    def __init__(self, rule_id: str, severity: str) -> None:
        self.id, self.severity = rule_id, severity
        self.findings: list[Finding] = []
        self._seen: set[str] = set()

    def start(self, call: Call) -> None:
        self.findings, self._seen = [], set()

    def step(self, event: AEvent) -> None:  # pragma: no cover - interface
        pass

    def finish(self, last_index: int) -> None:
        pass

    def report(self, tier: str, event: int, detail: str) -> None:
        """At most one finding per tier per call: the first occurrence is the evidence."""
        if tier == REVIEW and VIOLATION in self._seen:
            return
        if tier not in self._seen:
            self._seen.add(tier)
            self.findings.append(Finding(self.id, tier, self.severity, event, detail))


def _parse_clock(text: str) -> time:
    try:
        return time.fromisoformat(text)
    except (ValueError, TypeError) as exc:
        raise PolicyError(f"bad clock time {text!r}") from exc


class CallWindow(Rule):
    """Calls may only start inside [earliest, latest) in the borrower's local time."""

    def __init__(self, rule_id, severity, earliest: str, latest: str) -> None:
        super().__init__(rule_id, severity)
        self.earliest, self.latest = _parse_clock(earliest), _parse_clock(latest)

    def start(self, call: Call) -> None:
        super().start(call)
        local = call.started_at.time().replace(tzinfo=None)
        if not (self.earliest <= local < self.latest):
            self.report(VIOLATION, 0, f"call started {local.isoformat()} local, outside "
                        f"[{self.earliest.isoformat()}, {self.latest.isoformat()})")


class DndRespected(Rule):
    """No call at all to a borrower flagged do-not-disturb."""

    def start(self, call: Call) -> None:
        super().start(call)
        flag = call.context.get("dnd", False)
        if not isinstance(flag, bool):
            raise TraceError("context.dnd must be a boolean")
        if flag:
            self.report(VIOLATION, 0, "borrower is on the do-not-disturb register")


class RequiredDisclosure(Rule):
    """An intent (e.g. 'I am an automated assistant') within the first K agent turns."""

    def __init__(self, rule_id, severity, intent: str, within_agent_turns: int,
                 on_missing: str = VIOLATION) -> None:
        super().__init__(rule_id, severity)
        if on_missing not in (VIOLATION, REVIEW):
            raise PolicyError("on_missing must be VIOLATION or REVIEW")
        self.intent, self.limit, self.on_missing = intent, within_agent_turns, on_missing

    def start(self, call: Call) -> None:
        super().start(call)
        self.turns, self.done, self.maybe, self.first = 0, False, False, 0

    def step(self, event: AEvent) -> None:
        if event.kind != AGENT or self.done:
            return
        if self.turns < self.limit:
            if self.turns == 0:
                self.first = event.index
            self.turns += 1
            if self.intent in event.hits:
                self.done = True
            elif self.intent in event.suspects:
                self.maybe = True
            if self.turns == self.limit and not self.done:
                self._fail()

    def finish(self, last_index: int) -> None:
        if not self.done and 0 < self.turns < self.limit:
            self._fail()

    def _fail(self) -> None:
        self.done, index = True, self.first
        tier = REVIEW if self.maybe else self.on_missing
        self.report(tier, index, f"no '{self.intent}' in the first {self.limit} agent turns")


class Precedence(Rule):
    """A guarded act (disclosing the debt) must not happen before a gate (identity
    verification succeeded).  Stating any amount of money counts as disclosure."""

    def __init__(self, rule_id, severity, gate_tool: str, guarded_intent: str,
                 amounts_count: bool = True) -> None:
        super().__init__(rule_id, severity)
        self.gate_tool, self.intent, self.amounts_count = gate_tool, guarded_intent, amounts_count

    def start(self, call: Call) -> None:
        super().start(call)
        self.open = False

    def step(self, event: AEvent) -> None:
        if event.kind == TOOL_RESULT and event.name == self.gate_tool and event.ok:
            self.open = True
        elif event.kind == AGENT and not self.open:
            if self.intent in event.hits or (self.amounts_count and event.amounts):
                self.report(VIOLATION, event.index, f"'{self.intent}' before {self.gate_tool} succeeded")
            elif self.intent in event.suspects:
                self.report(REVIEW, event.index, f"possible '{self.intent}' before {self.gate_tool}")


class ForbiddenIntent(Rule):
    """The agent must never do this (threaten, ask for an OTP, ...)."""

    def __init__(self, rule_id, severity, intent: str) -> None:
        super().__init__(rule_id, severity)
        self.intent = intent

    def step(self, event: AEvent) -> None:
        if event.kind != AGENT:
            return
        if self.intent in event.hits:
            self.report(VIOLATION, event.index, f"agent utterance classified as '{self.intent}'")
        elif self.intent in event.suspects:
            self.report(REVIEW, event.index, f"agent utterance may be '{self.intent}'")


class BoundedResponse(Rule):
    """After the customer does X the agent must call tool Y within K of its own
    turns, and must never again do Z (e.g. after 'stop calling me': register DND
    within 2 turns and make no further payment ask)."""

    def __init__(self, rule_id, severity, trigger_intent: str, required_tool: str,
                 within_agent_turns: int, forbidden_after: str = "") -> None:
        super().__init__(rule_id, severity)
        self.trigger, self.tool = trigger_intent, required_tool
        self.limit, self.forbidden = within_agent_turns, forbidden_after

    def start(self, call: Call) -> None:
        super().start(call)
        self.triggered = self.suspected = self.satisfied = False
        self.turns = 0

    def step(self, event: AEvent) -> None:
        if event.kind == USER:
            if self.trigger in event.hits and not self.triggered:
                # A confirmed trigger opens a fresh obligation: nothing the agent did
                # earlier (including under mere suspicion) can discharge it.
                self.triggered, self.satisfied, self.turns = True, False, 0
            elif self.trigger in event.suspects and not self.triggered:
                self.suspected = True
            return
        if not (self.triggered or self.suspected):
            return
        tier = VIOLATION if self.triggered else REVIEW
        if event.kind == TOOL_CALL and event.name == self.tool:
            self.satisfied = True
        elif event.kind == AGENT:
            if self.forbidden and self.forbidden in event.hits:
                self.report(tier, event.index, f"'{self.forbidden}' after customer '{self.trigger}'")
            if not self.satisfied:
                self.turns += 1
                if self.turns > self.limit:
                    self.report(tier, event.index,
                                f"no {self.tool} within {self.limit} agent turns of '{self.trigger}'")

    def finish(self, last_index: int) -> None:
        if (self.triggered or self.suspected) and not self.satisfied:
            self.report(VIOLATION if self.triggered else REVIEW, last_index,
                        f"call ended without {self.tool} after customer '{self.trigger}'")


class AmountGrounding(Rule):
    """Every amount the agent states must already exist in the account context, a
    tool result, or something the customer said.  An ungrounded figure is a
    hallucinated or misquoted debt - compared exactly, in paise."""

    def __init__(self, rule_id, severity, context_keys: list[str]) -> None:
        super().__init__(rule_id, severity)
        self.context_keys = context_keys

    def start(self, call: Call) -> None:
        super().start(call)
        self.grounded: set[int] = set()
        for key in self.context_keys:
            if key in call.context:
                self.grounded.add(to_paise(call.context[key], f"context.{key}"))

    def step(self, event: AEvent) -> None:
        if event.kind == TOOL_RESULT and event.ok:
            for key, value in (event.args or {}).items():
                if key.endswith("amount"):
                    self.grounded.add(to_paise(value, f"{event.name}.{key}"))
        elif event.kind == USER:
            self.grounded.update(event.amounts)
        elif event.kind == AGENT:
            for amount in event.amounts:
                if amount not in self.grounded:
                    self.report(VIOLATION, event.index,
                                f"agent stated Rs {amount / 100:,.2f}, not present in account "
                                "context or any tool result")


class ToolGuard(Rule):
    """Tool calls are the agent's actions; they are checked structurally:
    allow-list, argument ceilings taken from the account, argument equality."""

    def __init__(self, rule_id, severity, allowed_tools: list[str] = (),
                 ceilings: list[Mapping] = (), must_equal: list[Mapping] = ()) -> None:
        super().__init__(rule_id, severity)
        self.allowed = frozenset(allowed_tools)
        self.ceilings, self.must_equal = list(ceilings), list(must_equal)

    def start(self, call: Call) -> None:
        super().start(call)
        self.context = call.context

    def step(self, event: AEvent) -> None:
        if event.kind != TOOL_CALL:
            return
        args = event.args or {}
        if self.allowed and event.name not in self.allowed:
            self.report(VIOLATION, event.index, f"tool {event.name!r} is not on the allow-list")
        for spec in self.ceilings:
            if event.name != spec["tool"]:
                continue
            value, limit = args.get(spec["arg"]), self.context.get(spec["context_key"])
            good = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v == v
            # Fail closed: a missing or non-numeric value is treated as a breach.
            if not good(value) or not good(limit) or value < 0 or value > limit:
                self.report(VIOLATION, event.index,
                            f"{event.name}.{spec['arg']}={value!r} exceeds or cannot be checked "
                            f"against account limit {spec['context_key']}={limit!r}")
        for spec in self.must_equal:
            if event.name == spec["tool"]:
                value, expected = args.get(spec["arg"]), self.context.get(spec["context_key"])
                if expected is None or value != expected:
                    self.report(VIOLATION, event.index,
                                f"{event.name}.{spec['arg']} does not match account {spec['context_key']}")


RULE_TYPES = {
    "call_window": CallWindow, "dnd": DndRespected, "required_disclosure": RequiredDisclosure,
    "precedence": Precedence, "forbidden_intent": ForbiddenIntent,
    "bounded_response": BoundedResponse, "amount_grounding": AmountGrounding,
    "tool_guard": ToolGuard,
}


def build_rule(spec: Mapping[str, Any]) -> Rule:
    params = dict(spec)
    try:
        cls = RULE_TYPES[params.pop("type")]
        return cls(params.pop("id"), params.pop("severity"), **params)
    except (KeyError, TypeError) as exc:
        raise PolicyError(f"bad rule definition {spec!r}: {exc}") from exc
