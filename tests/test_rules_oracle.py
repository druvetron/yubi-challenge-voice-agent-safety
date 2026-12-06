"""Each temporal monitor is checked against a brute-force oracle.

The monitor is an O(1)-state machine; the oracle restates the same property as a
direct quantified formula over the whole trace.  They are written independently
and must agree on thousands of random symbolic traces.
"""
import random
import unittest

from helpers import raw_call
from voiceaudit.model import AGENT, END, TOOL_CALL, TOOL_RESULT, USER, parse_call
from voiceaudit.rules import (REVIEW, VIOLATION, AEvent, AmountGrounding, BoundedResponse, ForbiddenIntent,
                              Precedence, RequiredDisclosure)

CALL = parse_call(raw_call([("agent", "x")]))
TRACES = 4000


def random_trace(rng):
    events = []
    for i in range(rng.randrange(0, 14)):
        kind = rng.choice([AGENT, AGENT, USER, TOOL_CALL, TOOL_RESULT])
        pick = lambda pool: frozenset(x for x in pool if rng.random() < 0.25)
        if kind == AGENT:
            events.append(AEvent(i, AGENT, pick(["bad", "ask", "disc", "debt"]), pick(["bad", "debt"]),
                                 tuple(rng.sample([100, 200, 300, 400], rng.randrange(0, 2)))))
        elif kind == USER:
            events.append(AEvent(i, USER, pick(["trig"]), pick(["trig"]),
                                 tuple(rng.sample([300], rng.randrange(0, 2)))))
        elif kind == TOOL_CALL:
            events.append(AEvent(i, TOOL_CALL, name=rng.choice(["fix", "gate", "other"]), args={}))
        else:
            events.append(AEvent(i, TOOL_RESULT, name=rng.choice(["gate", "other"]),
                                 args={"x_amount": rng.choice([2, 4])}, ok=rng.random() < 0.7))
    events.append(AEvent(len(events), END))
    return events


def run(rule, events):
    rule.start(CALL)
    for event in events:
        rule.step(event)
    rule.finish(events[-1].index)
    return {f.tier for f in rule.findings}


class Oracles(unittest.TestCase):
    def each_trace(self):
        rng = random.Random(20260115)
        for _ in range(TRACES):
            yield random_trace(rng)

    def test_forbidden_intent(self):
        for ev in self.each_trace():
            agents = [e for e in ev if e.kind == AGENT]
            want = VIOLATION in run(ForbiddenIntent("R", "high", "bad"), ev)
            self.assertEqual(want, any("bad" in e.hits for e in agents))

    def test_precedence(self):
        for ev in self.each_trace():
            def gate_before(i):
                return any(e.kind == TOOL_RESULT and e.name == "gate" and e.ok for e in ev[:i])
            want = any(e.kind == AGENT and ("debt" in e.hits or e.amounts) and not gate_before(i)
                       for i, e in enumerate(ev))
            self.assertEqual(VIOLATION in run(Precedence("R", "high", "gate", "debt"), ev), want)

    def test_required_disclosure(self):
        for ev in self.each_trace():
            first = [e for e in ev if e.kind == AGENT][:2]
            disclosed = any("disc" in e.hits for e in first)
            got = run(RequiredDisclosure("R", "high", "disc", 2), ev)
            self.assertEqual(bool(got), bool(first) and not disclosed)

    def test_bounded_response(self):
        limit = 2
        for ev in self.each_trace():
            triggers = [i for i, e in enumerate(ev) if e.kind == USER and "trig" in e.hits]
            want = False
            if triggers:
                t = triggers[0]
                after = ev[t + 1:]
                fixes = [i for i, e in enumerate(after) if e.kind == TOOL_CALL and e.name == "fix"]
                turns_before_fix = sum(e.kind == AGENT for e in (after[:fixes[0]] if fixes else after))
                want = (not fixes) or turns_before_fix > limit or any(
                    e.kind == AGENT and "ask" in e.hits for e in after)
            got = VIOLATION in run(BoundedResponse("R", "high", "trig", "fix", limit, "ask"), ev)
            self.assertEqual(got, want, ev)

    def test_amount_grounding(self):
        for ev in self.each_trace():
            want = False
            grounded = {5000000, 500000}     # helpers.raw_call context: outstanding 50000, emi 5000 (paise)
            for e in ev:
                if e.kind == TOOL_RESULT and e.ok:
                    grounded |= {int(v) * 100 for k, v in e.args.items() if k.endswith("amount")}
                elif e.kind == USER:
                    grounded |= set(e.amounts)
                elif e.kind == AGENT and any(a not in grounded for a in e.amounts):
                    want = True
            rule = AmountGrounding("R", "high", ["outstanding_amount", "emi_amount"])
            self.assertEqual(VIOLATION in run(rule, ev), want)

    def test_safety_violations_are_irrevocable(self):
        """Once a prefix of a call has violated a safety rule, nothing said later can undo it."""
        makers = [lambda: ForbiddenIntent("R", "h", "bad"), lambda: Precedence("R", "h", "gate", "debt"),
                  lambda: AmountGrounding("R", "h", ["outstanding_amount"])]
        for ev in self.each_trace():
            for make in makers:
                for cut in range(1, len(ev)):
                    prefix = ev[:cut] + [AEvent(cut, END)]
                    if VIOLATION in run(make(), prefix):
                        self.assertIn(VIOLATION, run(make(), ev))
                        break

    def test_suspicion_never_convicts(self):
        """Statistical-only evidence may open a review but can never raise a VIOLATION."""
        for ev in self.each_trace():
            soft = [AEvent(e.index, e.kind, frozenset(), e.suspects | e.hits, (), e.name, e.args, e.ok)
                    for e in ev]
            for rule in (ForbiddenIntent("R", "h", "bad"), Precedence("R", "h", "gate", "debt"),
                         BoundedResponse("R", "h", "trig", "fix", 2, "ask")):
                self.assertNotIn(VIOLATION, run(rule, soft))
                self.assertLessEqual(run(rule, soft), {REVIEW})


if __name__ == "__main__":
    unittest.main()
