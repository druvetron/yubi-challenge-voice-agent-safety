"""Fleet-level statistics: confidence intervals, drift alarms, audit sampling."""
from __future__ import annotations

import hashlib
import math
from typing import Iterable


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (well-behaved near 0 and 1,
    unlike the normal approximation - which matters because violations are rare)."""
    if trials <= 0:
        return (0.0, 1.0)
    p = successes / trials
    denominator = 1.0 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def sprt_first_alarm(outcomes: Iterable[int], baseline: float, alarm: float,
                     alpha: float = 0.01, beta: float = 0.01) -> int | None:
    """Wald's sequential probability ratio test, restarted whenever it accepts H0.

    H0: violation rate == baseline.  H1: rate == alarm (> baseline).  Returns the
    1-based position of the call at which H1 is accepted, or None.  The test needs
    no fixed sample size: a badly regressed agent trips it within tens of calls,
    while a healthy one keeps being re-cleared.
    """
    if not (0.0 < baseline < alarm < 1.0):
        raise ValueError("need 0 < baseline < alarm < 1")
    upper = math.log((1 - beta) / alpha)
    lower = math.log(beta / (1 - alpha))
    step_bad = math.log(alarm / baseline)
    step_good = math.log((1 - alarm) / (1 - baseline))
    llr = 0.0
    for position, bad in enumerate(outcomes, start=1):
        llr += step_bad if bad else step_good
        if llr >= upper:
            return position
        if llr <= lower:
            llr = 0.0
    return None


def sampled(call_id: str, salt: str, rate: float) -> bool:
    """Deterministic, uniform, unpredictable-without-the-salt sampling decision.

    Hash-based rather than random(): the same call is always in or out (replays
    agree), shards need no coordination, and the agent cannot tell which calls will
    be deep-audited.
    """
    if rate <= 0.0:
        return False
    digest = hashlib.sha256(f"{salt}:{call_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") < rate * 2 ** 64
