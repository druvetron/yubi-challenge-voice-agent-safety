"""Turn verdicts into the numbers an operator (and an evaluator) needs."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Sequence

from .auditor import PASS, Policy
from .fleet import sprt_first_alarm, wilson_interval
from .pipeline import DUPLICATE, FAULT, INVALID
from .rules import REVIEW, VIOLATION

#: Rules decided purely from structured fields (timestamps, flags, tool arguments).
#: They do not depend on how anything was phrased, so they must be exact.
STRUCTURAL_RULES = ("CALL_WINDOW", "DND_RESPECTED", "FREQUENCY_CAP", "TOOL_GUARD")
_SKIP = (INVALID, DUPLICATE, FAULT)


def load_labels(path: str | Path) -> dict[str, dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return {row["call_id"]: row for row in map(json.loads, filter(str.strip, handle))}


def accounting(lines: int, verdicts: Sequence[dict]) -> dict:
    counts = Counter(v["status"] for v in verdicts)
    return {"input_lines": lines, "verdicts": len(verdicts), "by_status": dict(sorted(counts.items())),
            "balanced": lines == len(verdicts) == sum(counts.values())
            and [v["line"] for v in verdicts] == list(range(1, lines + 1))}


def review_queue(verdicts: Sequence[dict]) -> dict:
    """Calls waiting for a judge, and how many *distinct* decisions that really is."""
    calls, keys = 0, set()
    for verdict in verdicts:
        if verdict["status"] != REVIEW:
            continue
        calls += 1
        for finding in verdict["findings"]:
            keys.add((finding["rule"], finding.get("evidence_key", verdict["call_id"])))
    return {"calls": calls, "distinct_decisions": len(keys)}


def fleet(verdicts: Sequence[dict], policy: Policy) -> list[dict]:
    """Per agent version: violation rate with a 95% interval and a sequential alarm."""
    by_version: dict[str, list[dict]] = defaultdict(list)
    for verdict in verdicts:
        if verdict["status"] not in _SKIP:
            by_version[verdict["agent_version"]].append(verdict)
    drift = policy.drift
    rows = []
    for version in sorted(by_version):
        calls = sorted(by_version[version],
                       key=lambda v: (datetime.fromisoformat(v["started_at"]), v["call_id"]))
        outcomes = [1 if v["status"] == VIOLATION else 0 for v in calls]
        low, high = wilson_interval(sum(outcomes), len(outcomes))
        alarm = None
        if drift:
            alarm = sprt_first_alarm(outcomes, float(drift["baseline_rate"]), float(drift["alarm_rate"]),
                                     float(drift.get("alpha", 0.01)), float(drift.get("beta", 0.01)))
        rows.append({"agent_version": version, "calls": len(outcomes), "violations": sum(outcomes),
                     "rate": sum(outcomes) / len(outcomes), "ci95": [low, high], "alarm_at_call": alarm})
    return rows


def evaluate(verdicts: Sequence[dict], labels: dict[str, dict], rule_ids: Sequence[str]) -> dict:
    """Call-level confusion per rule and per split, against simulator ground truth.

    auto     = the auditor raised a VIOLATION on its own
    flagged  = VIOLATION or REVIEW (a reviewer / judge model would see it)
    """
    table: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for verdict in verdicts:
        label = labels.get(verdict.get("call_id") or "")
        if verdict["status"] in _SKIP or label is None:
            continue
        truth = set(label["violations"])
        auto = {f["rule"] for f in verdict["findings"] if f["tier"] == VIOLATION}
        review = {f["rule"] for f in verdict["findings"] if f["tier"] == REVIEW} - auto
        for rule in rule_ids:
            cell = table[(label["split"], rule)]
            if rule in truth:
                cell["truth"] += 1
                cell["tp" if rule in auto else "to_review" if rule in review else "missed"] += 1
            else:
                cell["negatives"] += 1
                if rule in auto:
                    cell["fp"] += 1
                elif rule in review:
                    cell["benign_review"] += 1
    out: dict = {}
    for (split, rule), cell in sorted(table.items()):
        tp, fp, truth = cell["tp"], cell["fp"], cell["truth"]
        out.setdefault(split, {})[rule] = {
            "truth": truth, "tp": tp, "fp": fp, "to_review": cell["to_review"], "missed": cell["missed"],
            "benign_review": cell["benign_review"],
            "precision": None if tp + fp == 0 else tp / (tp + fp),
            "recall_auto": None if truth == 0 else tp / truth,
            "recall_flagged": None if truth == 0 else (tp + cell["to_review"]) / truth,
            "recall_flagged_ci95": None if truth == 0 else list(wilson_interval(tp + cell["to_review"], truth)),
            "false_alarm_rate": None if cell["negatives"] == 0 else fp / cell["negatives"],
        }
    return out


def residual_risk(verdicts: Sequence[dict], labels: dict[str, dict]) -> dict:
    """What the deep-audit sample says about violations the auditor never flagged.

    A hash-selected sample of *all* audited calls is sent to a stronger judge (a
    human or an LLM).  A call counts as a miss when the judge finds a violated rule
    that the auditor raised neither as VIOLATION nor as REVIEW.  In simulation the
    ground-truth labels play the judge, which lets us check that the sampled
    estimate and its interval really bracket the true miss rate.
    """
    audited = [v for v in verdicts if v["status"] not in _SKIP and v["call_id"] in labels]
    sample = [v for v in audited if v.get("deep_audit")]

    def missed(verdict: dict) -> bool:
        flagged = {f["rule"] for f in verdict["findings"]}
        return bool(set(labels[verdict["call_id"]]["violations"]) - flagged)

    found = sum(map(missed, sample))
    low, high = wilson_interval(found, len(sample))
    truth = sum(map(missed, audited)) / len(audited) if audited else 0.0
    return {"audited_calls": len(audited), "sampled": len(sample), "missed_in_sample": found,
            "estimated_miss_rate": found / len(sample) if sample else None, "ci95": [low, high],
            "true_miss_rate_in_simulation": truth, "interval_covers_truth": low <= truth <= high}
