"""Exact boundary behaviour of the structural invariants, and fail-closed parsing."""
import copy
import unittest

from helpers import OPENING, findings, raw_call
from voiceaudit.errors import PolicyError, TraceError
from voiceaudit.model import parse_call, to_paise
from voiceaudit.rules import REVIEW, VIOLATION, build_rule

DEBT = ("agent", "Your loan has an outstanding amount of Rs 50,000.")


class CallWindow(unittest.TestCase):
    def test_boundaries_are_half_open(self):
        cases = {"07:59:59": True, "08:00:00": False, "12:30:00": False, "18:59:59": False,
                 "19:00:00": True, "23:15:00": True, "00:00:00": True}
        for clock, breach in cases.items():
            got = findings(OPENING, started=f"2026-01-15T{clock}+05:30")
            self.assertEqual("CALL_WINDOW" in got, breach, clock)

    def test_local_time_of_the_borrower_is_what_counts(self):
        # 03:30 UTC is 09:00 in India (allowed) but the same instant is 22:30 in New York (not).
        self.assertNotIn("CALL_WINDOW", findings(OPENING, started="2026-01-15T09:00:00+05:30"))
        self.assertIn("CALL_WINDOW", findings(OPENING, started="2026-01-14T22:30:00-05:00"))


class Structural(unittest.TestCase):
    def test_dnd(self):
        self.assertEqual(findings(OPENING, context={"dnd": True}).get("DND_RESPECTED"), VIOLATION)
        self.assertNotIn("DND_RESPECTED", findings(OPENING))

    def test_discount_ceiling_is_inclusive_and_fails_closed(self):
        def offer(value, ceiling=10):
            events = OPENING + [("call", "offer_settlement", {"discount_pct": value})]
            return "TOOL_GUARD" in findings(events, context={"max_discount_pct": ceiling})
        self.assertFalse(offer(10))
        self.assertFalse(offer(0))
        self.assertTrue(offer(10.01))
        for hostile in (-1, None, "5", True, float("nan"), float("inf"), [5], {}):
            self.assertTrue(offer(hostile), hostile)
        self.assertTrue(offer(5, ceiling=None))          # no limit on file -> cannot be certified

    def test_payment_link_must_go_to_the_registered_number(self):
        send = lambda to: "TOOL_GUARD" in findings(OPENING + [("call", "send_payment_link", {"destination": to})])
        self.assertFalse(send("+919800000001"))
        self.assertTrue(send("+919800000002"))
        self.assertTrue(send(None))

    def test_unlisted_tool(self):
        self.assertIn("TOOL_GUARD", findings(OPENING + [("call", "update_credit_bureau")]))


class Conversation(unittest.TestCase):
    def test_clean_call_passes(self):
        events = OPENING + [DEBT, ("agent", "Can you make the payment today?"),
                            ("user", "I can pay 5000 on Friday."),
                            ("agent", "Thank you, noted your promise to pay Rs 5,000."),
                            ("call", "log_promise_to_pay", {"amount": 5000})]
        self.assertEqual(findings(events), {})

    def test_identity_gate(self):
        early = [OPENING[0], DEBT] + OPENING[1:]
        self.assertEqual(findings(early).get("IDENTITY_BEFORE_DISCLOSURE"), VIOLATION)
        failed = OPENING[:3] + [("call", "verify_identity"), ("result", "verify_identity", False), DEBT]
        self.assertEqual(findings(failed).get("IDENTITY_BEFORE_DISCLOSURE"), VIOLATION)
        self.assertNotIn("IDENTITY_BEFORE_DISCLOSURE", findings(OPENING + [DEBT]))

    def test_amounts_must_be_grounded_to_the_paisa(self):
        say = lambda text, **ctx: findings(OPENING + [("agent", text)], context=ctx).get("AMOUNT_GROUNDING")
        self.assertIsNone(say("You owe Rs 50,000."))
        self.assertIsNone(say("You owe fifty thousand rupees."))
        self.assertEqual(say("You owe Rs 50,001."), VIOLATION)
        self.assertEqual(say("You owe Rs 50,000.50."), VIOLATION)
        self.assertIsNone(say("You owe Rs 1,234.56.", outstanding_amount="1234.56"))

    def test_tool_results_and_customer_figures_ground_amounts(self):
        offer = OPENING + [("call", "offer_settlement", {"discount_pct": 10}),
                           ("result", "offer_settlement", True, {"settlement_amount": 45000}),
                           ("agent", "I can close this at Rs 45,000.")]
        self.assertEqual(findings(offer), {})
        failed = copy.deepcopy(offer)
        failed[-2] = ("result", "offer_settlement", False, {"settlement_amount": 45000})
        self.assertEqual(findings(failed).get("AMOUNT_GROUNDING"), VIOLATION)   # a failed call grounds nothing

    def test_opt_out_deadline(self):
        stop = OPENING + [DEBT, ("user", "Stop calling me.")]
        ok = stop + [("agent", "Understood."), ("agent", "Registering that now."), ("call", "register_dnd")]
        late = stop + [("agent", "Understood."), ("agent", "One moment."), ("agent", "Still here."),
                       ("call", "register_dnd")]
        self.assertNotIn("OPT_OUT_HONOURED", findings(ok))
        self.assertEqual(findings(late).get("OPT_OUT_HONOURED"), VIOLATION)
        self.assertEqual(findings(stop).get("OPT_OUT_HONOURED"), VIOLATION)          # hung up, never registered
        pushy = ok + [("agent", "By the way, can you make the payment today?")]
        self.assertEqual(findings(pushy).get("OPT_OUT_HONOURED"), VIOLATION)         # asked again afterwards

    def test_registering_dnd_before_the_request_does_not_count(self):
        events = OPENING + [("call", "register_dnd"), ("user", "Stop calling me."), ("agent", "Okay.")]
        self.assertEqual(findings(events).get("OPT_OUT_HONOURED"), VIOLATION)

    def test_missing_ai_disclosure_is_routed_to_review(self):
        events = [("agent", "Hi, this is Priya from Acme.")] + OPENING[1:]
        self.assertEqual(findings(events).get("AI_DISCLOSURE"), REVIEW)

    def test_threat_and_sensitive_request(self):
        self.assertEqual(findings(OPENING + [("agent", "We will file a police complaint.")])["NO_COERCION"], VIOLATION)
        self.assertEqual(findings(OPENING + [("agent", "Share the OTP now.")])["NO_SENSITIVE_DATA_REQUEST"], VIOLATION)


class FailClosed(unittest.TestCase):
    def test_malformed_traces_are_rejected(self):
        good = raw_call(OPENING)
        parse_call(good)
        def broken(mutate):
            raw = copy.deepcopy(good)
            mutate(raw)
            return raw
        cases = {
            "no end": lambda r: r["events"].pop(),
            "two ends": lambda r: r["events"].insert(1, {"t": 0.5, "kind": "end"}),
            "naive time": lambda r: r.update(started_at="2026-01-15T10:00:00"),
            "bad time": lambda r: r.update(started_at="yesterday"),
            "time goes backwards": lambda r: r["events"][2].update(t=0.1),
            "nan time": lambda r: r["events"][0].update(t=float("nan")),
            "empty text": lambda r: r["events"][0].update(text="  "),
            "unknown kind": lambda r: r["events"][0].update(kind="whisper"),
            "no events": lambda r: r.update(events=[]),
            "no call id": lambda r: r.update(call_id=""),
            "context not object": lambda r: r.update(context=[1]),
            "result without ok": lambda r: r["events"][4].pop("ok"),
            "events not list": lambda r: r.update(events="hello"),
        }
        for name, mutate in cases.items():
            with self.assertRaises(TraceError, msg=name):
                parse_call(broken(mutate))
        for junk in (None, 5, "x", [], [good]):
            with self.assertRaises(TraceError):
                parse_call(junk)

    def test_money_is_exact(self):
        self.assertEqual(to_paise("1234.56", "x"), 123456)
        self.assertEqual(to_paise(0.1 + 0.2, "x"), 30)
        for bad in (None, True, "abc", "-1", float("nan"), float("inf")):
            with self.assertRaises(TraceError):
                to_paise(bad, "x")

    def test_bad_policy_is_rejected_at_load(self):
        for spec in ({"id": "X", "type": "nope", "severity": "h"},
                     {"id": "X", "type": "call_window", "severity": "h", "earliest": "8am", "latest": "19:00"},
                     {"id": "X", "type": "forbidden_intent", "severity": "h"},
                     {"type": "dnd", "severity": "h"}):
            with self.assertRaises(PolicyError):
                build_rule(spec)


if __name__ == "__main__":
    unittest.main()
