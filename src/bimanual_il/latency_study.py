"""Task 8: design decision. Which fallback should the robot use when the policy answers late?

  (a) "hold"  : stop and hold the last action until the new chunk arrives
  (b) "chunk" : keep executing the rest of the previous ACT chunk while waiting

The experiment (scripts/latency_study.py) runs ACT with both fallbacks under 0, 20, 50, 100 ms
of injected latency (+ 350 ms, about your laptop's real ACT latency from Task 5), in simulated
time, and measures success rate and the largest commanded jump between two ticks.

YOU implement every function marked `TODO (you)`, then write the conclusion in your own words
(README, "Latency and the safety fallback"). Done when: `pytest tests/test_task8.py` passes, the plot exists, and
the conclusion says which fallback wins, by how much, and why.
"""

import numpy as np

ARM_JOINTS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]  # 14 values minus the two grippers (6, 13)


# --------------------------------------------------------------------------- #
# TODO (you)
# --------------------------------------------------------------------------- #


def latency_ticks(latency_ms: float, period_ms: float = 20.0, timeout_ms: float = 15.0) -> int:
    """How many ticks after sending a request its answer becomes usable.

    The k-th wait (k = 0 is the tick that sent the request) covers time up to
    k * period_ms + timeout_ms. Return the smallest k >= 0 with latency_ms <= k * period_ms +
    timeout_ms. This must match VirtualRequester in client.py (Task 6).
    Examples: 0 ms -> 0, 15 ms -> 0, 20 ms -> 1, 50 ms -> 2, 100 ms -> 5.
    Raise ValueError for a negative latency.
    """
    if latency_ms < 0:
        raise ValueError("latency_ms must be >= 0")
    import math
    k = math.ceil((latency_ms - timeout_ms) / period_ms - 1e-9)
    return max(0, int(k))



def max_jump(actions: np.ndarray, joints: list[int] | None = None) -> float:
    """Largest change of any commanded joint position between two consecutive ticks.

    actions: (T, 14) commanded actions, one row per tick. joints: columns to check
    (default ARM_JOINTS: the grippers open/close on purpose in one go, so leave them out).
    Return max over t >= 1 and the chosen joints of |actions[t] - actions[t-1]|, in the units
    of the actions (radians for arm joints). Fewer than 2 rows -> 0.0.

    Why: a fallback that holds and then resumes a time-aligned chunk skips the actions that were
    planned for the waiting ticks, and the arm is commanded to "jump". In simulation that costs
    nothing; on a real arm it is a jerk the motor controller has to absorb.
    """
    a = np.asarray(actions, dtype=np.float64)
    if len(a) < 2:
        return 0.0
    cols = ARM_JOINTS if joints is None else joints
    return float(np.abs(np.diff(a[:, cols], axis=0)).max())



def compare(hold: dict, chunk: dict) -> str:
    """Which fallback wins at one latency? Arguments are success summaries (Task 7:
    "rate", "ci_low", "ci_high").
    "chunk" if chunk's 95 % interval lies entirely above hold's, "hold" if the other way
    round, otherwise "tie" (the difference is within the noise of the episodes run)."""
    if chunk["ci_low"] > hold["ci_high"]:
        return "chunk"
    if hold["ci_low"] > chunk["ci_high"]:
        return "hold"
    return "tie"

