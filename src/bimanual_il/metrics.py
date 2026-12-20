"""Task 7: the validation metrics NEURA Gym names in the job posting:
skill success rate, time-to-validated-skill and data efficiency.

YOU implement every function marked `TODO (you)`. Everything else is plumbing.
Done when: `pytest tests/test_task7.py` passes (known values), and scripts/metrics_report.py
prints the results table for your four policies.

Why a confidence interval: 2 successes out of 3 is "67 %", but the true rate could be anything
from about 21 % to 94 %. A success rate without its interval invites wrong decisions
("ship it", "more data did not help"). The Wilson score interval stays inside [0, 1] and
behaves well for small n and for rates near 0 or 1, where the textbook p +- 1.96*sqrt(p(1-p)/n)
breaks down (it gives [0, 0] for 0 out of 50).

Wilson score interval for k successes in n trials, p = k / n, z = 1.96 for 95 %:
    center = (p + z^2 / (2n)) / (1 + z^2 / n)
    half   = z * sqrt(p (1 - p) / n + z^2 / (4 n^2)) / (1 + z^2 / n)
    interval = [center - half, center + half]
"""

import math
from datetime import datetime

Z95 = 1.96
RULES = ("lower_bound", "point")


# --------------------------------------------------------------------------- #
# TODO (you): success rate with a confidence interval
# --------------------------------------------------------------------------- #


def wilson_interval(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """95 % Wilson score interval (low, high) for `successes` out of `n` (formula above).

    Raise ValueError if n < 1 or successes is not in 0..n.
    Clip the result to [0, 1] (rounding can push it a hair outside).
    """
    if n < 1 or not (0 <= successes <= n):
        raise ValueError(f"need n >= 1 and 0 <= successes <= n, got {successes}/{n}")
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - half), min(1.0, center + half)



def success_summary(successes: list[bool]) -> dict:
    """Per-episode outcomes -> {"n", "successes", "rate", "ci_low", "ci_high"}.
    n = number of episodes; rate = successes / n; ci from wilson_interval.
    Raise ValueError for an empty list."""
    n = len(successes)
    if n == 0:
        raise ValueError("no episodes")
    k = int(sum(bool(s) for s in successes))
    low, high = wilson_interval(k, n)
    return {"n": n, "successes": k, "rate": k / n, "ci_low": low, "ci_high": high}



def is_validated(summary: dict, threshold: float, rule: str = "lower_bound") -> bool:
    """Does a policy count as a validated skill?
    rule "lower_bound": ci_low >= threshold  (95 % sure the true rate reaches the threshold)
    rule "point":       rate   >= threshold  (the measured rate alone; optimistic)
    Raise ValueError for an unknown rule."""
    if rule == "lower_bound":
        return summary["ci_low"] >= threshold
    if rule == "point":
        return summary["rate"] >= threshold
    raise ValueError(f"unknown rule {rule!r}, expected one of {RULES}")



# --------------------------------------------------------------------------- #
# TODO (you): time-to-validated-skill
# --------------------------------------------------------------------------- #


def time_to_validated_skill(data_ready: datetime, evaluations: list[dict], threshold: float,
                            rule: str = "lower_bound") -> dict:
    """From "data ready" to the FIRST evaluation (by its "finished" time) that validates.

    evaluations: dicts with "policy" (str), "finished" (datetime, when its evaluation ended),
      "summary" (from success_summary) and "compute_s" (training + evaluation seconds spent on
      that policy alone).
    Returns {"validated": bool, "policy": name or None,
             "hours": wall-clock hours data_ready -> that evaluation's "finished" (or None),
             "compute_hours": that policy's compute_s / 3600 (or None)}.
    Ignore evaluations that finished before data_ready (they cannot use this data).

    Why both numbers: wall-clock time is what a customer waits (queues, breaks, re-runs);
    compute time is what the pipeline itself needs. A big gap between them = process waste.
    """
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}, expected one of {RULES}")
    candidates = [e for e in evaluations if e["finished"] >= data_ready]
    for e in sorted(candidates, key=lambda e: e["finished"]):
        if is_validated(e["summary"], threshold, rule):
            return {
                "validated": True,
                "policy": e["policy"],
                "hours": (e["finished"] - data_ready).total_seconds() / 3600.0,
                "compute_hours": e["compute_s"] / 3600.0,
            }
    return {"validated": False, "policy": None, "hours": None, "compute_hours": None}



# --------------------------------------------------------------------------- #
# TODO (you): data efficiency
# --------------------------------------------------------------------------- #


def data_efficiency(small: dict, large: dict, n_small: int, n_large: int) -> dict:
    """Compare the same model trained on n_small vs n_large demos (summaries from success_summary).

    Returns {"rate_small", "rate_large",
             "gain": rate_large - rate_small,
             "gain_per_10_demos": gain / (n_large - n_small) * 10,
             "intervals_overlap": True if the two Wilson intervals overlap,
             "verdict": "more data helped"  if large's interval lies entirely above small's,
                        "more data hurt"    if entirely below,
                        "no clear difference" otherwise}
    Raise ValueError if n_large <= n_small.
    (Non-overlapping 95 % intervals is a conservative check, not a formal test: it says
    "different" less often than a proper two-proportion test would.)
    """
    if n_large <= n_small:
        raise ValueError("n_large must be greater than n_small")
    gain = large["rate"] - small["rate"]
    overlap = not (large["ci_low"] > small["ci_high"] or large["ci_high"] < small["ci_low"])
    if large["ci_low"] > small["ci_high"]:
        verdict = "more data helped"
    elif large["ci_high"] < small["ci_low"]:
        verdict = "more data hurt"
    else:
        verdict = "no clear difference"
    return {
        "rate_small": small["rate"],
        "rate_large": large["rate"],
        "gain": gain,
        "gain_per_10_demos": gain / (n_large - n_small) * 10,
        "intervals_overlap": overlap,
        "verdict": verdict,
    }

