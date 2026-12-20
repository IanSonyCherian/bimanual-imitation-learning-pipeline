"""Task 6: robot client. A 50 Hz control loop that asks the inference service (Task 5) for
actions and never lets a late or bad answer stall or endanger the robot.

YOU implement every part marked `TODO (you)`. Everything else is plumbing.
Done when: `pytest tests/test_task6.py` passes. The key test runs the loop against an
artificially slow fake service and shows (1) the fallback is used and (2) the loop rate stays
at 50 Hz.

How one control step (a "tick", 20 ms) works:
  1. Need a new plan and no request in flight?  Send one (state + camera frame if needed).
  2. Wait for the answer, but at most `timeout_s` (default 15 ms, leaves 5 ms of the tick for
     the robot itself). A late answer is NOT cancelled: it stays "pending" and is picked up
     at a later tick. At most ONE request is in flight: a slow server must not be flooded.
  3. Execute the next planned action. No plan? Fallback:
       "hold"  : repeat the last executed action (robot keeps its pose)
       "chunk" : keep executing the rest of the previous action chunk (ACT), if any left
  4. Count everything: requests, late answers, missed deadlines (holds), errors.

Two ways to run the same Controller:
  - ThreadedRequester: real time. The request runs in a background thread; the loop is paced
    by the wall clock. This is how a real robot runs.
  - VirtualRequester: simulated time. The answer is computed at once, but released only after
    `latency_s` of virtual time. Deterministic and independent of laptop speed: used by the
    tests, the evaluation (Task 7, latency 0) and the latency study (Task 8: 0/20/50/100 ms).
"""

import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import asdict, dataclass, field

import numpy as np

from bimanual_il.inference import STATE_DIM, encode_image

PERIOD_S = 0.02     # 50 Hz
TIMEOUT_S = 0.015   # max wait for an answer inside one tick
FALLBACKS = ("hold", "chunk")
SOURCES = ("plan", "chunk", "hold")  # where a tick's action came from


# --------------------------------------------------------------------------- #
# Plumbing: policies the client can talk to
# --------------------------------------------------------------------------- #


class HttpPolicy:
    """The deployed service (Task 5) over HTTP. __call__(state, image) -> (N, 14) actions."""

    def __init__(self, url: str, http_timeout_s: float = 2.0):
        import httpx

        self._http = httpx.Client(base_url=url, timeout=http_timeout_s)
        health = self._http.get("/health").json()
        self.name = health["policy"]
        self.chunk_size = int(health["chunk_size"])
        self.uses_image = bool(health.get("uses_image", True))

    def __call__(self, state: np.ndarray, image: np.ndarray | None) -> np.ndarray:
        body = {"state": np.asarray(state, dtype=np.float32).tolist()}
        if image is not None:
            body["image_b64"], body["image_shape"] = encode_image(image)
        r = self._http.post("/act", json=body)
        r.raise_for_status()  # 400 / 500 -> exception -> the controller counts an error
        return np.asarray(r.json()["actions"], dtype=np.float32)

    def close(self) -> None:
        self._http.close()


class FakePolicy:
    """Test double. Returns `chunk_size` rows; row i = state + offset + i * step.
    Optional: delay_s (sleeps, for real-time tests), fail=True (raises), bad="nan"|"shape"."""

    def __init__(self, chunk_size=1, delay_s=0.0, offset=0.1, step=0.01, uses_image=False,
                 fail=False, bad=None):
        self.chunk_size, self.delay_s, self.offset, self.step = chunk_size, delay_s, offset, step
        self.uses_image, self.fail, self.bad = uses_image, fail, bad
        self.name, self.calls, self.images_seen = "fake", 0, 0

    def __call__(self, state, image):
        self.calls += 1
        self.images_seen += image is not None
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail:
            raise ConnectionError("fake service down")
        rows = np.arange(self.chunk_size, dtype=np.float32)[:, None] * self.step
        out = (np.asarray(state, np.float32)[None, :] + self.offset + rows).astype(np.float32)
        if self.bad == "nan":
            out[0, 3] = np.nan
        elif self.bad == "shape":
            out = out[:, :7]
        return out


# --------------------------------------------------------------------------- #
# Plumbing: requesters (real time vs simulated time)
# --------------------------------------------------------------------------- #


class _ThreadPending:
    def __init__(self, future):
        self._future = future

    def wait(self, timeout_s: float):
        """Answer, or None if not ready within timeout_s. Re-raises the policy's exception."""
        try:
            return self._future.result(timeout=timeout_s)
        except FutureTimeout:
            return None


class ThreadedRequester:
    """Real time: each request runs in ONE background worker thread."""

    def __init__(self, policy):
        self.policy = policy
        self.uses_image = bool(getattr(policy, "uses_image", False))
        self._pool = ThreadPoolExecutor(max_workers=1)

    def submit(self, state, image):
        return _ThreadPending(self._pool.submit(self.policy, state, image))

    def close(self):
        self._pool.shutdown(wait=True, cancel_futures=True)


class _VirtualPending:
    def __init__(self, result, error, latency_s, period_s):
        self._result, self._error = result, error
        self._latency_s, self._period_s = latency_s, period_s
        self._waits = 0  # k-th wait happens k ticks after the request was sent

    def wait(self, timeout_s: float):
        ready = self._latency_s <= self._waits * self._period_s + timeout_s + 1e-9
        self._waits += 1
        if not ready:
            return None
        if self._error is not None:
            raise self._error
        return self._result


class VirtualRequester:
    """Simulated time: the policy runs immediately (the simulation is paused meanwhile), but the
    answer is released only once `latency_s` of virtual time has passed. The k-th wait on a
    request (k = 0 at the tick it was sent) covers virtual time up to k * period_s + timeout_s.
    Example, latency 50 ms, period 20 ms, timeout 15 ms: ready at k = 2 (2*20 + 15 = 55 >= 50).
    """

    def __init__(self, policy, latency_s: float = 0.0, period_s: float = PERIOD_S):
        self.policy, self.latency_s, self.period_s = policy, latency_s, period_s
        self.uses_image = bool(getattr(policy, "uses_image", False))

    def submit(self, state, image):
        try:
            result, error = self.policy(state, image), None
        except Exception as e:  # noqa: BLE001  (delivered to the controller at wait())
            result, error = None, e
        return _VirtualPending(result, error, self.latency_s, self.period_s)

    def close(self):
        pass


# --------------------------------------------------------------------------- #
# Plumbing: statistics
# --------------------------------------------------------------------------- #


@dataclass
class TickStats:
    ticks: int = 0           # control steps executed
    requests: int = 0        # requests sent
    answers: int = 0         # valid answers received
    late_answers: int = 0    # answers that arrived one or more ticks after they were sent
    missed: int = 0          # ticks without a planned action -> held the last action
    chunk_fallback: int = 0  # ticks that kept executing the previous chunk while waiting
    errors: int = 0          # exceptions, NaN/inf answers, wrong shapes

    def as_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# TODO (you): the controller
# --------------------------------------------------------------------------- #


def _valid(answer) -> bool:
    """Plumbing helper: True if answer is a (N >= 1, 14) array of finite numbers."""
    a = np.asarray(answer)
    return a.ndim == 2 and a.shape[0] >= 1 and a.shape[1] == STATE_DIM and bool(np.isfinite(a).all())


class Controller:
    """Turns a stream of (possibly late, possibly bad) service answers into exactly one safe
    action per tick.

    execute_steps: how many actions of each answer to execute before asking again.
      1 for your own policies (one action per answer). ACT returns 100; LeRobot's own
      evaluation executes all 100 (n_action_steps = 100) before asking again.
    fallback: what to do when the plan is used up and the next answer is not there yet.
    """

    def __init__(self, requester, timeout_s: float = TIMEOUT_S, fallback: str = "hold",
                 execute_steps: int = 1):
        if fallback not in FALLBACKS:
            raise ValueError(f"fallback must be one of {FALLBACKS}, got {fallback!r}")
        if execute_steps < 1:
            raise ValueError("execute_steps must be >= 1")
        self.requester, self.timeout_s = requester, timeout_s
        self.fallback, self.execute_steps = fallback, execute_steps
        self.reset()

    def reset(self) -> None:
        """Plumbing: forget everything (call at the start of each episode)."""
        self.pending = None       # the request in flight (has .wait(timeout_s)), or None
        self.pending_age = 0      # completed ticks since `pending` was sent
        self.queue: list[np.ndarray] = []  # remaining actions of the current answer, in order
        self.executed = 0         # actions executed from the current answer so far
        self.last_action: np.ndarray | None = None
        self.last_source: str | None = None  # "plan" | "chunk" | "hold" for the latest tick
        self.stats = TickStats()

    def tick(self, state: np.ndarray, image_fn) -> np.ndarray:
        """One control step. Returns ONE action, shape (14,), float32, always finite.

        state: current joint reading (14,). image_fn: call it to get the camera frame; only call
        it when you actually send a request AND self.requester.uses_image (rendering costs time).

        Steps:
        1. plan_ok = self.executed < self.execute_steps and the queue is not empty.
           If not plan_ok and nothing is pending: send a request
           (self.requester.submit(state, image or None)), set pending_age = 0, count it.
        2. If something is pending: answer = self.pending.wait(self.timeout_s).
           - It raises  -> count an error, drop the pending request (answer = None).
           - It returns something not _valid -> count an error, drop it (answer = None).
           - It returns None -> still pending: pending_age += 1 (at the end of this tick is fine).
        3. Valid answer: count it (late_answers too if pending_age > 0). Time-align it: the first
           pending_age actions belong to ticks that are already over, so start at
           min(pending_age, len(answer) - 1). Fill the queue from there, executed = 0,
           pending = None.
        4. Choose the action, set self.last_source:
           - plan valid (executed < execute_steps and queue not empty): pop the next action
             from the queue, executed += 1, source "plan"
           - else if fallback == "chunk" and queue not empty: pop the next action,
             executed += 1, count chunk_fallback, source "chunk"
           - else HOLD: the last action, or a copy of `state` if there is none yet
             (ALOHA actions are joint position targets: commanding the current reading means
             "stay where you are"). Count missed, source "hold".
        5. last_action = action, count the tick, return a float32 copy.
        """
        plan_ok = self.executed < self.execute_steps and len(self.queue) > 0
        if not plan_ok and self.pending is None:
            image = image_fn() if self.requester.uses_image else None
            self.pending = self.requester.submit(state, image)
            self.pending_age = 0
            self.stats.requests += 1

        # 2. wait (at most timeout_s) for the answer
        answer = None
        if self.pending is not None:
            try:
                answer = self.pending.wait(self.timeout_s)
            except Exception:  # noqa: BLE001  any service failure = fallback, never a crash
                self.stats.errors += 1
                self.pending = None
                answer = None
            else:
                if answer is None:
                    self.pending_age += 1          # still in flight
                elif not _valid(answer):
                    self.stats.errors += 1
                    self.pending = None
                    answer = None

        # 3. valid answer: count it, time-align it, refill the queue
        if answer is not None:
            self.stats.answers += 1
            if self.pending_age > 0:
                self.stats.late_answers += 1
            answer = np.asarray(answer, dtype=np.float32)
            start = min(self.pending_age, len(answer) - 1)
            self.queue = list(answer[start:])
            self.executed = 0
            self.pending = None

        # 4. choose the action: plan, else chunk, else hold
        if self.executed < self.execute_steps and self.queue:
            action = self.queue.pop(0)
            self.executed += 1
            self.last_source = "plan"
        elif self.fallback == "chunk" and self.queue:
            action = self.queue.pop(0)
            self.executed += 1
            self.stats.chunk_fallback += 1
            self.last_source = "chunk"
        else:
            action = self.last_action if self.last_action is not None else np.array(state)
            self.stats.missed += 1
            self.last_source = "hold"

        # 5. remember it, count the tick, return a safe copy
        self.last_action = np.asarray(action, dtype=np.float32).copy()
        self.stats.ticks += 1
        return self.last_action.copy()



# --------------------------------------------------------------------------- #
# TODO (you): the control loop
# --------------------------------------------------------------------------- #


@dataclass
class EpisodeResult:
    seed: int
    success: bool
    steps: int                 # ticks executed (stops early on success)
    max_reward: float          # best reward level reached (4 = success)
    overruns: int              # ticks that ended after their deadline (real time only)
    tick_ms: np.ndarray        # time between consecutive tick starts, ms (len = steps - 1)
    sources: list[str] = field(default_factory=list)  # controller.last_source per tick
    stats: dict = field(default_factory=dict)          # controller.stats.as_dict() at the end
    renders: int = 0           # camera frames rendered (plumbing fills it in)


def run_episode(sim, controller: Controller, seed: int, max_steps: int = 400,
                period_s: float = PERIOD_S, realtime: bool = True,
                success_reward: float = 4.0) -> EpisodeResult:
    """Run one episode. sim has reset(seed) -> state, step(action) -> (state, reward), render().

    1. state = sim.reset(seed); controller.reset().
    2. Each tick: note the tick start (time.perf_counter()), action = controller.tick(state,
       sim.render), state, reward = sim.step(action); track max_reward; record
       controller.last_source. Stop right after the step where reward >= success_reward.
    3. realtime=True: pace the loop on an ABSOLUTE schedule: deadline_k = t_start + k * period_s.
       Sleep until the next deadline (time.sleep(deadline - now)). Do not use
       time.sleep(period_s): the work inside the tick would add up and the loop would drift.
       If a tick ends after its deadline: count an overrun and re-anchor the schedule to now
       (a robot cannot catch up by running ticks faster).
       realtime=False: no sleeping (simulated time; as fast as the CPU allows).
    4. tick_ms = np.diff(tick starts) * 1000.
    """
    state = sim.reset(seed)
    controller.reset()
    starts: list[float] = []
    sources: list[str] = []
    max_reward, overruns, success = 0.0, 0, False
    t_start, k = time.perf_counter(), 0

    for _ in range(max_steps):
        starts.append(time.perf_counter())
        action = controller.tick(state, sim.render)
        state, reward = sim.step(action)
        max_reward = max(max_reward, float(reward))
        sources.append(controller.last_source)
        if reward >= success_reward:
            success = True
            break
        if realtime:
            k += 1
            deadline = t_start + k * period_s     # absolute schedule, no drift
            now = time.perf_counter()
            if now > deadline:
                overruns += 1
                t_start, k = now, 0               # re-anchor, don't catch up
            else:
                time.sleep(deadline - now)

    return EpisodeResult(
        seed=seed, success=success, steps=len(starts), max_reward=max_reward,
        overruns=overruns, tick_ms=np.diff(starts) * 1000.0,
        sources=sources, stats=controller.stats.as_dict(),
    )



# --------------------------------------------------------------------------- #
# Plumbing: fake simulator for tests, summaries
# --------------------------------------------------------------------------- #


class FakeSim:
    """Test double for AlohaSim: state moves to the commanded action, reward 4 at step
    `succeed_at` (or never), optional busy work per step."""

    def __init__(self, succeed_at: int | None = None, step_cost_s: float = 0.0):
        self.succeed_at, self.step_cost_s = succeed_at, step_cost_s
        self.render_count, self.steps, self.actions = 0, 0, []

    def reset(self, seed):
        self.steps, self.actions, self.render_count = 0, [], 0
        return np.zeros(STATE_DIM, np.float32)

    def step(self, action):
        if self.step_cost_s:
            time.sleep(self.step_cost_s)
        self.steps += 1
        self.actions.append(np.array(action))
        done = self.succeed_at is not None and self.steps >= self.succeed_at
        return np.asarray(action, np.float32), 4.0 if done else 0.0

    def render(self):
        self.render_count += 1
        return np.zeros((480, 640, 3), np.uint8)


def longest_run(sources: list[str], value: str = "hold") -> int:
    best = run = 0
    for s in sources:
        run = run + 1 if s == value else 0
        best = max(best, run)
    return best


def summarize(results: list[EpisodeResult]) -> dict:
    """Aggregate episodes for reports (plumbing)."""
    ticks = sum(r.steps for r in results)
    tot = {k: sum(r.stats.get(k, 0) for r in results) for k in TickStats().as_dict()}
    tick_ms = np.concatenate([r.tick_ms for r in results]) if results else np.array([])
    pct = (lambda q: float(np.percentile(tick_ms, q))) if tick_ms.size else (lambda q: 0.0)
    return {
        "episodes": len(results),
        "successes": int(sum(r.success for r in results)),
        "success_rate": float(np.mean([r.success for r in results])) if results else 0.0,
        "mean_steps": float(np.mean([r.steps for r in results])) if results else 0.0,
        "max_reward_mean": float(np.mean([r.max_reward for r in results])) if results else 0.0,
        "ticks": ticks,
        "missed_rate": tot["missed"] / ticks if ticks else 0.0,
        "chunk_fallback_rate": tot["chunk_fallback"] / ticks if ticks else 0.0,
        "longest_hold_ticks": max((longest_run(r.sources) for r in results), default=0),
        "overrun_rate": sum(r.overruns for r in results) / ticks if ticks else 0.0,
        "tick_ms": {"p50": pct(50), "p99": pct(99), "max": float(tick_ms.max()) if tick_ms.size else 0.0},
        "renders": int(sum(r.renders for r in results)),
        "totals": tot,
    }
