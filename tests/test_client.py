"""Robot client tests. Run from the repo root: pytest tests/test_client.py -q

Groups (run one with -k):
  controller   simulated time, deterministic: requests, holds, errors, chunks, time alignment
  loop         run_episode: early stop, sources, real-time pacing with a slow fake service
"""

import time

import numpy as np
import pytest

from bimanual_il import client as C

S0 = np.zeros(14, np.float32)


def ctrl(latency_s=0.0, chunk=1, execute_steps=1, fallback="hold", **policy_kw):
    policy = C.FakePolicy(chunk_size=chunk, **policy_kw)
    req = C.VirtualRequester(policy, latency_s=latency_s)
    return C.Controller(req, fallback=fallback, execute_steps=execute_steps), policy


def no_image():
    raise AssertionError("image_fn must not be called for a policy without images")


def run_ticks(c, n, state=S0, image_fn=no_image):
    return [c.tick(state, image_fn) for _ in range(n)]


# ------------------------------- controller ------------------------------- #


def test_controller_rejects_bad_config():
    req = C.VirtualRequester(C.FakePolicy())
    with pytest.raises(ValueError):
        C.Controller(req, fallback="pray")
    with pytest.raises(ValueError):
        C.Controller(req, execute_steps=0)


def test_controller_no_latency_one_request_per_tick():
    c, policy = ctrl()
    actions = run_ticks(c, 10)
    assert policy.calls == 10
    s = c.stats
    assert (s.ticks, s.requests, s.answers, s.missed, s.late_answers, s.errors) == (10, 10, 10, 0, 0, 0)
    np.testing.assert_allclose(actions[0], S0 + 0.1)
    assert c.last_source == "plan"


def test_controller_returns_float32_shape_14_copy():
    c, _ = ctrl()
    a = c.tick(S0, no_image)
    assert a.shape == (14,) and a.dtype == np.float32
    a[:] = 99.0  # caller scribbles on it
    assert not np.any(c.last_action == 99.0)


def test_controller_latency_holds_and_counts_missed():
    # 50 ms latency, 20 ms ticks, 15 ms timeout: answer usable 2 ticks after sending.
    c, _policy = ctrl(latency_s=0.05)
    sources = []
    for _ in range(9):
        c.tick(S0, no_image)
        sources.append(c.last_source)
    assert sources == ["hold", "hold", "plan"] * 3
    s = c.stats
    assert (s.requests, s.answers, s.late_answers, s.missed) == (3, 3, 3, 6)


def test_controller_first_hold_is_current_state():
    c, _ = ctrl(latency_s=0.05)
    state = np.arange(14, dtype=np.float32)
    np.testing.assert_allclose(c.tick(state, no_image), state)


def test_controller_hold_repeats_last_action():
    c, _ = ctrl(latency_s=0.05)
    run_ticks(c, 3)                      # hold, hold, plan
    planned = c.last_action.copy()
    held = c.tick(np.full(14, 5.0, np.float32), no_image)  # new request in flight -> hold
    assert c.last_source == "hold"
    np.testing.assert_allclose(held, planned)


def test_controller_one_request_in_flight():
    c, policy = ctrl(latency_s=1.0)      # 1 s: 50 ticks
    run_ticks(c, 30)
    assert c.stats.requests == 1 and policy.calls == 1
    assert c.stats.missed == 30


def test_controller_error_falls_back_and_retries():
    c, _policy = ctrl(fail=True)
    run_ticks(c, 5)
    assert c.stats.errors == 5 and c.stats.missed == 5
    assert c.stats.requests == 5         # retried every tick, never more than one in flight


@pytest.mark.parametrize("bad", ["nan", "shape"])
def test_controller_bad_answer_never_executed(bad):
    c, _ = ctrl(bad=bad)
    state = np.arange(14, dtype=np.float32)
    a = c.tick(state, no_image)
    assert np.isfinite(a).all() and a.shape == (14,)
    np.testing.assert_allclose(a, state)  # held, not the bad answer
    assert c.stats.errors == 1 and c.stats.answers == 0


def test_controller_executes_chunk_in_order():
    c, policy = ctrl(chunk=10, execute_steps=5)
    actions = run_ticks(c, 10)
    assert policy.calls == 2              # asks again after 5 actions
    np.testing.assert_allclose([a[0] for a in actions[:5]], 0.1 + 0.01 * np.arange(5), atol=1e-6)
    assert c.stats.missed == 0


def test_controller_time_aligns_late_chunk():
    # Answer usable 2 ticks after sending: the first 2 actions are for ticks already over.
    c, _ = ctrl(latency_s=0.05, chunk=10, execute_steps=10)
    actions = run_ticks(c, 3)
    np.testing.assert_allclose(actions[2][0], 0.1 + 0.01 * 2, atol=1e-6)


def test_controller_hold_vs_chunk_fallback():
    # ACT-like: 10-action chunks, replan after 4, answers take 2 ticks.
    hold, _ = ctrl(latency_s=0.05, chunk=10, execute_steps=4, fallback="hold")
    chunk, _ = ctrl(latency_s=0.05, chunk=10, execute_steps=4, fallback="chunk")
    run_ticks(hold, 40)
    run_ticks(chunk, 40)
    assert hold.stats.missed > 10 and hold.stats.chunk_fallback == 0
    assert chunk.stats.missed == 2        # only the very first wait: there is no chunk yet
    assert chunk.stats.chunk_fallback > 10


def test_controller_image_only_when_needed():
    c, policy = ctrl(uses_image=True, chunk=10, execute_steps=10)
    renders = []

    def image_fn():
        renders.append(1)
        return np.zeros((480, 640, 3), np.uint8)

    run_ticks(c, 20, image_fn=image_fn)
    assert len(renders) == 2 == policy.images_seen  # one frame per request, not per tick


def test_controller_reset_clears_state():
    c, _ = ctrl(latency_s=1.0)
    run_ticks(c, 3)
    c.reset()
    assert c.pending is None and c.stats.ticks == 0 and c.last_action is None


# ---------------------------------- loop ---------------------------------- #


def test_loop_stops_at_success_and_records():
    c, _ = ctrl(latency_s=0.05)
    r = C.run_episode(C.FakeSim(succeed_at=7), c, seed=0, realtime=False)
    assert r.success and r.steps == 7 and r.max_reward == 4.0
    assert r.sources[:3] == ["hold", "hold", "plan"] and len(r.sources) == 7
    assert r.tick_ms.shape == (6,)
    assert r.stats["ticks"] == 7 and r.overruns == 0


def test_loop_runs_full_episode_without_success():
    c, _ = ctrl()
    r = C.run_episode(C.FakeSim(), c, seed=0, max_steps=50, realtime=False)
    assert not r.success and r.steps == 50 and r.max_reward == 0.0


def test_loop_resets_between_episodes():
    c, _ = ctrl()
    C.run_episode(C.FakeSim(), c, seed=0, max_steps=20, realtime=False)
    r = C.run_episode(C.FakeSim(), c, seed=1, max_steps=20, realtime=False)
    assert r.stats["ticks"] == 20


def test_loop_simulated_time_does_not_sleep():
    c, _ = ctrl()
    t = time.perf_counter()
    C.run_episode(C.FakeSim(), c, seed=0, max_steps=200, realtime=False)
    assert time.perf_counter() - t < 1.0  # 200 ticks at 50 Hz would take 4 s


def test_loop_keeps_50hz_with_slow_service():
    """Key test: the service needs 70 ms, the loop must still tick every 20 ms and fall back."""
    policy = C.FakePolicy(delay_s=0.07)
    req = C.ThreadedRequester(policy)
    try:
        c = C.Controller(req, fallback="hold")
        t = time.perf_counter()
        r = C.run_episode(C.FakeSim(), c, seed=0, max_steps=50, realtime=True)
        wall = time.perf_counter() - t
    finally:
        req.close()
    assert 0.9 <= wall <= 1.3, f"50 ticks took {wall:.2f} s, expected ~1.0 s"
    assert abs(np.median(r.tick_ms) - 20.0) < 3.0
    assert r.stats["missed"] >= 30          # most ticks had to hold
    assert r.stats["answers"] >= 8          # but answers still came in (about every 4th tick)
    assert r.stats["requests"] <= r.stats["answers"] + 1  # never more than one in flight
    assert r.overruns <= 3


def test_loop_fast_service_no_misses():
    req = C.ThreadedRequester(C.FakePolicy(delay_s=0.0))
    try:
        r = C.run_episode(C.FakeSim(), C.Controller(req), seed=0, max_steps=25, realtime=True)
    finally:
        req.close()
    assert r.stats["missed"] <= 1 and abs(np.median(r.tick_ms) - 20.0) < 3.0


def test_loop_counts_overruns_and_reanchors():
    # Every step takes 30 ms: the 20 ms deadline is always missed, but no catch-up burst.
    c, _ = ctrl()
    r = C.run_episode(C.FakeSim(step_cost_s=0.03), c, seed=0, max_steps=10, realtime=True)
    assert r.overruns >= 8
    assert r.tick_ms.min() >= 25.0
