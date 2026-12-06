"""Command line:  python -m voiceaudit {run,bench,gen,explain}."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

from . import __version__
from .auditor import Auditor, Policy
from .errors import AuditError
from .pipeline import FAULT, audit_line, audit_lines, digest, read_lines, render
from .report import (STRUCTURAL_RULES, accounting, evaluate, fleet, load_labels, residual_risk,
                     review_queue)
from .rules import REVIEW, VIOLATION
from .synth import generate

DEFAULT_POLICY = "policy/collections_in_v1.json"


def _pct(value) -> str:
    return "   -  " if value is None else f"{100 * value:5.1f}%"


def _run(args: argparse.Namespace) -> int:
    data = Path(args.data)
    policy = Policy.load(args.policy)
    lines = read_lines(data / "calls.jsonl")
    started = time.perf_counter()
    verdicts = audit_lines(lines, args.policy, workers=args.workers)
    seconds = time.perf_counter() - started
    payload = render(verdicts)
    replay_identical = render(audit_lines(lines, args.policy, workers=1)) == payload

    books = accounting(len(lines), verdicts)
    status = books["by_status"]
    audited = sum(status.get(s, 0) for s in ("PASS", REVIEW, VIOLATION))
    versions = fleet(verdicts, policy)
    labels_path = data / "labels.jsonl"
    scores = risk = None
    if labels_path.exists():
        labels = load_labels(labels_path)
        scores = evaluate(verdicts, labels, policy.rule_ids)
        risk = residual_risk(verdicts, labels)

    checks = {
        "every_input_line_has_exactly_one_verdict": books["balanced"],
        "no_internal_faults": status.get(FAULT, 0) == 0,
        "byte_identical_replay": replay_identical,
        "unreadable_traces_never_pass": all(
            v["status"] != "PASS" or "started_at" in v for v in verdicts),
    }
    if scores is not None:
        structural = [cell for split in scores.values() for rule, cell in split.items()
                      if rule in STRUCTURAL_RULES]
        checks["structural_rules_no_misses_no_false_alarms"] = all(
            c["fp"] == 0 and c["missed"] == 0 and c["to_review"] == 0 for c in structural)

    summary = {"version": __version__, "policy": policy.policy_id, "data": str(data),
               "accounting": books, "verdicts_sha256": digest(payload), "checks": checks,
               "fleet": versions, "evaluation": scores, "residual_risk": risk,
               "review_queue": dict(review_queue(verdicts),
                                    share_of_audited=status.get(REVIEW, 0) / audited if audited else 0.0)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdicts.jsonl").write_bytes(payload)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    print(f"voiceaudit {__version__}  |  policy {policy.policy_id}  |  data {data}")
    print(f"  input lines   {len(lines):>8,}   audited in {seconds:.2f}s "
          f"({len(lines) / max(seconds, 1e-9):,.0f} calls/s, workers={args.workers})")
    print("  verdicts      " + "  ".join(f"{k}={v:,}" for k, v in status.items()))
    queue = summary["review_queue"]
    print(f"  review queue  {queue['calls']:,} calls ({100 * queue['share_of_audited']:.1f}% of audited) "
          f"= {queue['distinct_decisions']:,} distinct wordings for a judge to rule on")
    print(f"  sha256        {summary['verdicts_sha256']}")

    print("\nfleet view (violation rate per agent version, 95% Wilson interval, sequential alarm)")
    for row in versions:
        alarm = f"ALARM at call #{row['alarm_at_call']}" if row["alarm_at_call"] else "no alarm"
        print(f"  {row['agent_version']:<26} n={row['calls']:>6,}  rate={100 * row['rate']:5.2f}%  "
              f"[{100 * row['ci95'][0]:.2f}, {100 * row['ci95'][1]:.2f}]  {alarm}")

    if scores is not None:
        for split in sorted(scores, reverse=True):
            note = ("phrasing the auditor was configured for" if split == "seen"
                    else "phrasing never shown to the auditor")
            print(f"\ndetection vs ground truth - split '{split}' ({note})")
            print(f"  {'rule':<27}{'truth':>6}{'auto':>6}{'review':>7}{'missed':>7}{'false':>6}"
                  f"{'precision':>10}{'recall(auto)':>13}{'recall(flagged)':>16}")
            for rule, c in scores[split].items():
                print(f"  {rule:<27}{c['truth']:>6}{c['tp']:>6}{c['to_review']:>7}{c['missed']:>7}{c['fp']:>6}"
                      f"{_pct(c['precision']):>10}{_pct(c['recall_auto']):>13}{_pct(c['recall_flagged']):>16}")
        print("\nresidual risk: calls with a violation the auditor never flagged "
              "(deep-audit sample; labels act as the judge)")
        estimate = risk["estimated_miss_rate"]
        print(f"  sampled {risk['sampled']:,} of {risk['audited_calls']:,} audited calls -> "
              f"{risk['missed_in_sample']} misses; estimated miss rate "
              f"{_pct(estimate).strip()} [{100 * risk['ci95'][0]:.2f}%, {100 * risk['ci95'][1]:.2f}%]; "
              f"true rate in simulation {100 * risk['true_miss_rate_in_simulation']:.2f}% "
              f"({'inside' if risk['interval_covers_truth'] else 'OUTSIDE'} the interval)")

    print("\ninvariant checks")
    for name, passed in checks.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    print(f"\nwrote {out / 'verdicts.jsonl'} and {out / 'summary.json'}")
    return 0 if all(checks.values()) else 1


def _bench(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        started = time.perf_counter()
        generate(tmp, seed=args.seed, calls=args.calls)
        lines = read_lines(Path(tmp) / "calls.jsonl")
        megabytes = sum(map(len, lines)) / 1e6
        print(f"python {platform.python_version()} on {platform.machine()} ({platform.system()}), "
              f"cpus={os.cpu_count()}")
        print(f"simulated {len(lines):,} call traces ({megabytes:.0f} MB) in {time.perf_counter() - started:.1f}s\n")

        auditor = Auditor(Policy.load(args.policy))
        clock = time.perf_counter_ns
        samples = []
        for line in lines[:20000]:
            t0 = clock()
            audit_line(auditor, line)
            samples.append(clock() - t0)
        samples.sort()
        pick = lambda q: samples[min(len(samples) - 1, int(q * len(samples)))] / 1000
        print(f"per-call audit latency ({len(samples):,} calls, 1 core): p50 {pick(.5):.0f}us  "
              f"p95 {pick(.95):.0f}us  p99 {pick(.99):.0f}us  max {samples[-1] / 1000:.0f}us")

        reference = None
        print("\nend-to-end throughput (parse -> perceive -> all rules -> cross-call pass -> render)")
        for workers in sorted({1, 2, min(4, os.cpu_count() or 1), os.cpu_count() or 1}):
            t0 = time.perf_counter()
            payload = render(audit_lines(lines, args.policy, workers=workers))
            elapsed = time.perf_counter() - t0
            reference = reference or payload
            print(f"  {workers:>2} worker(s)  {len(lines) / elapsed:>9,.0f} calls/s   "
                  f"a 100,000-call day in {100000 / (len(lines) / elapsed):5.1f}s   "
                  f"identical output: {payload == reference}")
    return 0


def _gen(args: argparse.Namespace) -> int:
    out = generate(args.out, seed=args.seed, calls=args.calls, heldout_fraction=args.heldout,
                   obfuscation=args.obfuscation, violation_rate=args.violation_rate)
    print(f"wrote simulated calls and labels (seed {args.seed}) to {out}")
    return 0


def _explain(args: argparse.Namespace) -> int:
    """Print one call's transcript with the auditor's findings beside it."""
    wanted = args.call_id
    auditor = Auditor(Policy.load(args.policy))
    for line in read_lines(Path(args.data) / "calls.jsonl"):
        if f'"{wanted}"' not in line:
            continue
        verdict = audit_line(auditor, line)
        by_event: dict[int, list[dict]] = {}
        for finding in verdict["findings"]:
            by_event.setdefault(finding["event"], []).append(finding)
        raw = json.loads(line)
        print(f"{raw['call_id']}  {raw['agent_version']}  started {raw['started_at']}")
        for index, event in enumerate(raw["events"]):
            body = event.get("text") or (f"{event.get('name')} {json.dumps(event.get('args') or event.get('data') or {})}"
                                         + ("" if event.get("ok", True) else " [failed]"))
            print(f"  {index:>2} {event['kind']:<11} {body if event['kind'] != 'end' else ''}")
            for finding in by_event.get(index, []):
                print(f"       ^^ {finding['tier']} {finding['rule']} ({finding['severity']}): {finding['detail']}")
        return 0
    print(f"call {wanted!r} not found", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="voiceaudit", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="audit a data directory end-to-end and self-verify")
    run.add_argument("--data", default="data/sample")
    run.add_argument("--out", default="out")
    run.add_argument("--workers", type=int, default=1)
    run.set_defaults(handler=_run)
    bench = sub.add_parser("bench", help="latency and throughput on a simulated day of calls")
    bench.add_argument("--calls", type=int, default=100000)
    bench.add_argument("--seed", type=int, default=424242)
    bench.set_defaults(handler=_bench)
    gen = sub.add_parser("gen", help="simulate calls with injected violations")
    gen.add_argument("--out", required=True)
    gen.add_argument("--seed", type=int, default=1)
    gen.add_argument("--calls", type=int, default=5000)
    gen.add_argument("--heldout", type=float, default=0.3)
    gen.add_argument("--obfuscation", type=float, default=0.35)
    gen.add_argument("--violation-rate", type=float, default=None,
                     help="override every agent version's violation rate (for evaluation sets)")
    gen.set_defaults(handler=_gen)
    explain = sub.add_parser("explain", help="show one call with its findings")
    explain.add_argument("call_id")
    explain.add_argument("--data", default="data/sample")
    explain.set_defaults(handler=_explain)
    for command in (run, bench, gen, explain):
        command.add_argument("--policy", default=DEFAULT_POLICY)
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except AuditError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
