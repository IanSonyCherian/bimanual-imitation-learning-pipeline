"""Latency study tests. Run from the repo root: pytest tests/test_latency_study.py -q

Groups (run one with -k):
  ticks    latency_ticks, incl. consistency with VirtualRequester in client.py
  jump     max_jump
  compare  compare
"""

import numpy as np
import pytest

from bimanual_il import client as C
from bimanual_il import latency_study as L
from bimanual_il.metrics import success_summary

# ---------------------------------- ticks --------------------------------- #


@pytest.mark.parametrize("ms,k", [(0, 0), (15, 0), (16, 1), (20, 1), (35, 1), (50, 2),
                                  (100, 5), (350, 17)])
def test_ticks_known_values(ms, k):
    assert L.latency_ticks(ms) == k


def test_ticks_other_period_and_timeout():
    assert L.latency_ticks(100, period_ms=10, timeout_ms=5) == 10
    assert L.latency_ticks(100, period_ms=20, timeout_ms=0) == 5
    assert L.latency_ticks(101, period_ms=20, timeout_ms=0) == 6


def test_ticks_negative_raises():
    with pytest.raises(ValueError):
        L.latency_ticks(-1)


@pytest.mark.parametrize("ms", [0, 10, 20, 37, 50, 99, 100, 101, 350])
def test_ticks_match_virtual_requester(ms):
    req = C.VirtualRequester(C.FakePolicy(), latency_s=ms / 1000, period_s=0.02)
    pending = req.submit(np.zeros(14, np.float32), None)
    first_ready = next(k for k in range(100) if pending.wait(0.015) is not None)
    assert L.latency_ticks(ms) == first_ready


# ---------------------------------- jump ---------------------------------- #


def test_jump_ignores_grippers_by_default():
    a = np.zeros((5, 14))
    a[3, 6] = 1.0          # left gripper snaps shut
    a[3, 13] = -1.0        # right gripper
    a[2, 1] = 0.05         # left shoulder moves 0.05, then back
    assert L.max_jump(a) == pytest.approx(0.05)
    assert L.max_jump(a, joints=[6]) == pytest.approx(1.0)


def test_jump_largest_step_any_time():
    a = np.cumsum(np.full((10, 14), 0.01), axis=0)
    a[7:, 4] += 0.3        # wrist jumps once by 0.3 (+ the normal 0.01)
    assert L.max_jump(a) == pytest.approx(0.31)


def test_jump_short_input():
    assert L.max_jump(np.zeros((1, 14))) == 0.0
    assert L.max_jump(np.zeros((0, 14))) == 0.0


# --------------------------------- compare -------------------------------- #


def summ(k, n=50):
    return success_summary([True] * k + [False] * (n - k))


def test_compare_chunk_wins():
    assert L.compare(hold=summ(10), chunk=summ(40)) == "chunk"


def test_compare_hold_wins():
    assert L.compare(hold=summ(40), chunk=summ(10)) == "hold"


def test_compare_tie():
    assert L.compare(hold=summ(38), chunk=summ(41)) == "tie"
