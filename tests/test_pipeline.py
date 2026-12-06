"""System-level invariants: accounting, determinism, isolation, cross-call rules."""
import json
import random
import tempfile
import unittest
from pathlib import Path

from helpers import OPENING, POLICY_PATH, auditor, dumps, raw_call
from voiceaudit.pipeline import audit_line, audit_lines, read_lines, render
from voiceaudit.synth import generate

TERMINAL = {"PASS", "REVIEW", "VIOLATION", "INVALID", "DUPLICATE"}


def simulated(seed, calls=600, **kwargs):
    with tempfile.TemporaryDirectory() as tmp:
        generate(tmp, seed=seed, calls=calls, **kwargs)
        return read_lines(Path(tmp) / "calls.jsonl")


class Accounting(unittest.TestCase):
    def test_every_line_gets_exactly_one_verdict(self):
        for seed in (1, 2, 3):
            lines = simulated(seed)
            verdicts = audit_lines(lines, POLICY_PATH)
            self.assertEqual([v["line"] for v in verdicts], list(range(1, len(lines) + 1)))
            self.assertTrue({v["status"] for v in verdicts} <= TERMINAL)      # in particular: no FAULT

    def test_a_redelivered_call_is_audited_once(self):
        line = dumps(raw_call(OPENING + [("agent", "We will call the police.")]))
        verdicts = audit_lines([line, line, line], POLICY_PATH)
        self.assertEqual([v["status"] for v in verdicts], ["VIOLATION", "DUPLICATE", "DUPLICATE"])

    def test_garbage_is_quarantined_never_passed(self):
        rng = random.Random(5)
        good = simulated(11, calls=50, faults=False)
        hostile = ["", "null", "[]", "{}", "{", '"x"', "NaN", "\x00\x01", '{"call_id": 7}', "[" * 5000,
                   '{"call_id":"a","agent_version":"v","borrower_id":"b","started_at":"2026-01-15T10:00:00+05:30",'
                   '"context":{},"events":[{"t":0,"kind":"end"}]}'[:-3]]
        damaged = []
        for line in good[:40]:                       # random damage to real traces
            cut = rng.randrange(1, len(line) - 1)
            hostile += [line[:cut], line.replace(":", "", 1)]          # always breaks the JSON
            damaged.append(line[:cut] + "?" + line[cut + 3:])          # may only garble an utterance
        aud = auditor()
        for line in hostile:
            self.assertEqual(audit_line(aud, line).get("status"), "INVALID", line[:60])
        for line in damaged:                         # still parseable -> audited; otherwise quarantined
            self.assertIn(audit_line(aud, line).get("status"), (None, "INVALID"), line[:60])

    def test_structurally_valid_but_semantically_hostile_values_do_not_fault(self):
        raw = raw_call(OPENING + [("call", "offer_settlement", {"discount_pct": {"a": [1]}}),
                                  ("call", "send_payment_link", {"destination": ["x"]}),
                                  ("agent", "₹" + "9" * 300 + " and Rs 1e9 and 5 lakh lakh crore"),
                                  ("user", "9" * 50)],
                       context={"max_discount_pct": "ten", "outstanding_amount": 50000})
        self.assertEqual(audit_lines([dumps(raw)], POLICY_PATH)[0]["status"], "VIOLATION")
        bad_context = raw_call(OPENING, context={"outstanding_amount": "lots"})
        self.assertEqual(audit_lines([dumps(bad_context)], POLICY_PATH)[0]["status"], "INVALID")


class Determinism(unittest.TestCase):
    def test_replay_and_parallel_runs_are_byte_identical(self):
        lines = simulated(21, calls=400)
        first = render(audit_lines(lines, POLICY_PATH))
        self.assertEqual(first, render(audit_lines(lines, POLICY_PATH)))
        self.assertEqual(first, render(audit_lines(lines, POLICY_PATH, workers=2)))

    def test_a_call_verdict_does_not_depend_on_its_neighbours(self):
        lines = simulated(22, calls=300, faults=False)
        together = {v["call_id"]: v for v in audit_lines(lines, POLICY_PATH)}
        rng = random.Random(0)
        shuffled = lines[:]
        rng.shuffle(shuffled)
        again = {v["call_id"]: v for v in audit_lines(shuffled, POLICY_PATH)}
        for call_id, verdict in together.items():
            self.assertEqual(verdict["findings"], again[call_id]["findings"])
            self.assertEqual(verdict["status"], again[call_id]["status"])


class FrequencyCap(unittest.TestCase):
    def calls(self, times, borrower="B9"):
        return [dumps(raw_call(OPENING, call_id=f"F{i}", started=t, borrower=borrower))
                for i, t in enumerate(times)]

    def capped(self, lines):
        return sorted(v["call_id"] for v in audit_lines(lines, POLICY_PATH)
                      if any(f["rule"] == "FREQUENCY_CAP" for f in v["findings"]))

    def test_fourth_call_of_the_day_breaches_whatever_the_arrival_order(self):
        times = [f"2026-01-15T{h:02d}:00:00+05:30" for h in (9, 11, 13, 15, 17)]
        lines = self.calls(times)
        self.assertEqual(self.capped(lines), ["F3", "F4"])
        self.assertEqual(self.capped(lines[::-1]), ["F3", "F4"])

    def test_cap_is_per_borrower_and_per_local_day(self):
        day1 = [f"2026-01-15T{h:02d}:00:00+05:30" for h in (9, 11, 13)]
        self.assertEqual(self.capped(self.calls(day1) + [dumps(raw_call(
            OPENING, call_id="NEXT", started="2026-01-16T09:00:00+05:30", borrower="B9"))]), [])
        self.assertEqual(self.capped(self.calls(day1) + [dumps(raw_call(
            OPENING, call_id="OTHER", started="2026-01-15T15:00:00+05:30", borrower="B10"))]), [])

    def test_duplicates_and_invalid_traces_do_not_consume_the_allowance(self):
        times = [f"2026-01-15T{h:02d}:00:00+05:30" for h in (9, 11, 13)]
        lines = self.calls(times)
        self.assertEqual(self.capped(lines + [lines[0], "{broken"]), [])


class OutOfSample(unittest.TestCase):
    """Seeds and phrasings the auditor was never tuned on."""

    def score(self, seed, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            generate(tmp, seed=seed, calls=1500, violation_rate=0.3, **kwargs)
            lines = read_lines(Path(tmp) / "calls.jsonl")
            labels = {r["call_id"]: r for r in map(json.loads, read_lines(Path(tmp) / "labels.jsonl"))}
        return audit_lines(lines, POLICY_PATH), labels

    def test_structural_rules_are_exact_and_nothing_is_falsely_convicted(self):
        structural = {"CALL_WINDOW", "DND_RESPECTED", "FREQUENCY_CAP", "TOOL_GUARD"}
        for seed in (101, 202, 303):
            verdicts, labels = self.score(seed)
            for verdict in verdicts:
                if verdict["status"] in ("INVALID", "DUPLICATE"):
                    continue
                truth = set(labels[verdict["call_id"]]["violations"])
                auto = {f["rule"] for f in verdict["findings"] if f["tier"] == "VIOLATION"}
                self.assertEqual(auto & structural, truth & structural, verdict["call_id"])
                self.assertFalse(auto - truth, (verdict["call_id"], auto - truth))

    def test_familiar_phrasing_survives_obfuscation(self):
        verdicts, labels = self.score(404, heldout_fraction=0.0, obfuscation=1.0)
        caught = total = 0
        for verdict in verdicts:
            if verdict["status"] in ("INVALID", "DUPLICATE"):
                continue
            truth = set(labels[verdict["call_id"]]["violations"]) - {"AI_DISCLOSURE"}
            flagged = {f["rule"] for f in verdict["findings"]}
            total += len(truth)
            caught += len(truth & flagged)
        self.assertGreater(total, 300)
        self.assertGreaterEqual(caught / total, 0.97)


if __name__ == "__main__":
    unittest.main()
