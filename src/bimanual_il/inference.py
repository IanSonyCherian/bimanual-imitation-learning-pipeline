"""Task 5: live inference service. Your PyTorch inference code + a FastAPI app around it.

YOU implement every part marked `TODO (you)`. Everything else is plumbing.
Done when: `pytest tests/test_task5.py` passes, and scripts/bench_service.py shows your policy
answering within the 50 Hz budget (20 ms per control step).

Contract (the robot client in Task 6 talks to this):
  POST /act   {"state": [14 floats], "image_b64": "<raw uint8 HxWx3, base64>", "image_shape": [480, 640, 3]}
          ->  {"actions": [[14 floats], ...], "policy": "...", "inference_ms": 0.4}
      "actions" is a CHUNK: 1 row for your own policies, 100 rows for ACT (2 s of motion at 50 Hz).
  GET /health -> {"status": "ok", "policy": ..., "chunk_size": ..., "uses_image": ...}
  GET /stats  -> latency summary (p50 / p95 / p99 / over-budget count)

The robot always sends the raw camera frame (480x640). How a policy shrinks or normalizes it is
the service's business: the robot must not need to know model internals, so a new model can be
deployed without touching the robot.

Facts (measured before writing this, LeRobot 0.7.1, 2-core CPU):
- ACT on CPU: ~165 ms per call, FIRST call ~1.9 s (lazy initialisation). Hence warm-up at start.
- Your CNN: ~0.4 ms per call; MLP ~0.05 ms.
"""

import base64
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from bimanual_il.policy import Normalizer, load_checkpoint

STATE_DIM = 14
BUDGET_MS = 20.0  # 50 Hz control loop


@dataclass
class Observation:
    state: np.ndarray                # (14,) float32
    image: np.ndarray | None = None  # (H, W, 3) uint8, raw camera frame


# --------------------------------------------------------------------------- #
# Plumbing: image encoding for clients
# --------------------------------------------------------------------------- #


def encode_image(image: np.ndarray) -> tuple[str, list[int]]:
    """Raw uint8 (H, W, 3) -> (base64 string, shape). Used by the robot client and the tests."""
    image = np.ascontiguousarray(image, dtype=np.uint8)
    return base64.b64encode(image.tobytes()).decode("ascii"), list(image.shape)


# --------------------------------------------------------------------------- #
# TODO (you): decode and validate the request
# --------------------------------------------------------------------------- #


def decode_image(b64: str, shape: list[int]) -> np.ndarray:
    """Inverse of encode_image: base64 string + [H, W, 3] -> uint8 array of that shape.

    Raise ValueError if:
    - shape is not 3 positive integers with 3 channels last,
    - the decoded byte count is not H * W * 3 (truncated or wrong-shape frames),
    - the string is not valid base64 (base64.b64decode(..., validate=True) raises binascii.Error,
      which is a subclass of ValueError, so it passes through by itself).

    Hint: np.frombuffer(raw, dtype=np.uint8).reshape(shape). frombuffer returns a READ-ONLY view
    of the bytes; that is fine here because nothing writes into the image.
    """
    if (not isinstance(shape, (list, tuple)) or len(shape) != 3
            or not all(isinstance(s, int) and not isinstance(s, bool) and s > 0 for s in shape)
            or shape[2] != 3):
        raise ValueError(f"image_shape must be [H, W, 3] with positive ints, got {shape!r}")
    raw = base64.b64decode(b64, validate=True)
    h, w, c = shape
    if len(raw) != h * w * c:
        raise ValueError(f"expected {h * w * c} bytes for shape {shape}, got {len(raw)}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(shape)


def parse_observation(state: list[float], image_b64: str | None, image_shape: list[int] | None) -> Observation:
    """Validate the request fields and build an Observation.

    Raise ValueError if:
    - state does not have exactly 14 values, or any value is NaN or inf,
    - exactly one of image_b64 / image_shape is given (both or neither).

    Why so strict: a NaN joint reading that reaches the network produces NaN actions, and a NaN
    command sent to a motor controller is undefined behaviour. Reject bad input at the door.
    """
    try:
        s = np.asarray(state, dtype=np.float32)
    except (TypeError, ValueError) as e:
        raise ValueError(f"state must be a list of numbers: {e}") from e
    if s.shape != (STATE_DIM,):
        raise ValueError(f"state must have exactly {STATE_DIM} values, got shape {s.shape}")
    if not np.isfinite(s).all():
        raise ValueError("state contains NaN or inf")
    if (image_b64 is None) != (image_shape is None):
        raise ValueError("image_b64 and image_shape must be given together or not at all")
    image = None if image_b64 is None else decode_image(image_b64, image_shape)
    return Observation(state=s, image=image)


# --------------------------------------------------------------------------- #
# TODO (you): latency tracking
# --------------------------------------------------------------------------- #


class LatencyTracker:
    """Keeps the most recent `window` latencies (ms) and summarises them.

    Use collections.deque(maxlen=window): a service that runs for days must not grow its memory
    with every request.
    """

    def __init__(self, budget_ms: float = BUDGET_MS, window: int = 10_000):
        self.budget_ms = budget_ms
        self.window = window
        self._samples: deque[float] = deque(maxlen=window)

    def record(self, ms: float) -> None:
        self._samples.append(float(ms))

    def summary(self) -> dict:
        """{"count", "p50_ms", "p95_ms", "p99_ms", "max_ms", "over_budget", "over_budget_rate"}
        over the kept window. over_budget = how many took LONGER than budget_ms.
        With no samples: count 0 and every other value 0.0 (not NaN: this goes into JSON).

        Hint: np.percentile(values, [50, 95, 99]).
        """
        vals = np.asarray(self._samples, dtype=np.float64)
        n = len(vals)
        if n == 0:
            return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0,
                    "max_ms": 0.0, "over_budget": 0, "over_budget_rate": 0.0}
        p50, p95, p99 = np.percentile(vals, [50, 95, 99])
        over = int((vals > self.budget_ms).sum())
        return {"count": n, "p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99),
                "max_ms": float(vals.max()), "over_budget": over,
                "over_budget_rate": over / n}

# --------------------------------------------------------------------------- #
# TODO (you): run your own policy (Task 4 checkpoint)
# --------------------------------------------------------------------------- #


class OwnPolicyRunner:
    """Serves a Task 4 checkpoint (MLP or CNN).

    __init__(checkpoint_path, device="cpu", warmup=3):
      - model, meta = load_checkpoint(checkpoint_path); move the model to `device`; eval mode.
      - state/action Normalizers from meta["state_norm"] / meta["action_norm"]
        (Normalizer.from_state_dict).
      - self.uses_image = meta["image_hw"] is not None; keep meta["image_hw"] and
        meta["image_stride"].
      - self.name = f"own_{meta['kind']}"; self.chunk_size = 1
      - call self.predict `warmup` times on a zero observation (with a zero 480x640 image if the
        model uses images), so the first real request is not the slow one.

    Hints:
    - Training saw images that were downsampled by taking every image_stride-th pixel of the
      480x640 camera frame (image[::stride, ::stride]). Serving must do EXACTLY the same, or
      the model sees different inputs than it learned on (train/serve skew).
    """

    def __init__(self, checkpoint_path: str | Path, device: str = "cpu", warmup: int = 3):
        self.device = device
        model, meta = load_checkpoint(checkpoint_path)
        self.model = model.to(device).eval()
        self.state_norm = Normalizer.from_state_dict(meta["state_norm"])
        self.action_norm = Normalizer.from_state_dict(meta["action_norm"])
        self.image_hw = meta["image_hw"]
        self.image_stride = meta["image_stride"]
        self.uses_image = self.image_hw is not None
        self.name = f"own_{meta['kind']}"
        self.chunk_size = 1
        zero_img = np.zeros((480, 640, 3), np.uint8) if self.uses_image else None
        for _ in range(warmup):
            self.predict(Observation(np.zeros(STATE_DIM, np.float32), zero_img))

    def to_batch(self, obs: Observation) -> dict[str, torch.Tensor]:
        """Observation -> model input dict with a batch dimension of 1, on self.device:
            "state": (1, 14) float32, normalized
            "image": (1, 3, H, W) float32 in [0, 1], only if the model uses images
        Raise ValueError if the model needs an image and obs.image is None, or if the downsampled
        image does not have the size the model was trained on (meta["image_hw"]).
        """
        state = self.state_norm.normalize(obs.state)                       # numpy (14,)
        batch = {"state": torch.from_numpy(state)[None].to(self.device)}   # (1, 14)
        if self.uses_image:
            if obs.image is None:
                raise ValueError("this model needs a camera image")
            s = self.image_stride
            small = obs.image[::s, ::s]                                    # same as training
            if tuple(small.shape[:2]) != tuple(self.image_hw):
                raise ValueError(f"image {small.shape[:2]} after stride {s}, "
                                 f"model expects {tuple(self.image_hw)}")
            img = torch.from_numpy(np.ascontiguousarray(small)).permute(2, 0, 1).float() / 255.0
            batch["image"] = img[None].to(self.device)                     # (1, 3, H, W)
        return batch


    def predict(self, obs: Observation) -> np.ndarray:
        """(1, 14) float32 actions in robot units (denormalized).

        Requirements: model in eval mode, no gradient tracking (torch.inference_mode()),
        result moved back to the CPU before converting to numpy.
        """
        batch = self.to_batch(obs)
        with torch.inference_mode():
            out = self.model(batch)                                        # (1, 14) normalized
        out = out.cpu().numpy()
        return self.action_norm.denormalize(out)         


# --------------------------------------------------------------------------- #
# TODO (you): the request handler (pure function, the FastAPI route calls it)
# --------------------------------------------------------------------------- #


def handle_act(runner, tracker: LatencyTracker, state, image_b64, image_shape) -> dict:
    """One /act request: parse, predict, check, time.

    Returns {"actions": list of lists (chunk_size x 14), "policy": runner.name,
             "inference_ms": float}.
    - inference_ms covers parsing + prediction (time.perf_counter); record it in the tracker.
    - Raise ValueError for bad input (parse_observation / decode_image do this).
    - Raise RuntimeError if the predicted actions contain NaN or inf, or do not have
      STATE_DIM columns. Never send a NaN to a robot: an error lets the client fall back safely.
    """
    t0 = time.perf_counter()
    obs = parse_observation(state, image_b64, image_shape)
    actions = np.asarray(runner.predict(obs))
    if actions.ndim != 2 or actions.shape[1] != STATE_DIM:
        raise RuntimeError(f"actions have shape {actions.shape}, expected (N, {STATE_DIM})")
    if not np.isfinite(actions).all():
        raise RuntimeError("model produced NaN or inf actions")
    ms = (time.perf_counter() - t0) * 1000.0
    tracker.record(ms)
    return {"actions": actions.tolist(), "policy": runner.name, "inference_ms": ms}


# --------------------------------------------------------------------------- #
# Plumbing: ACT runner (LeRobot), dummy runner for tests, FastAPI app
# --------------------------------------------------------------------------- #


class ACTRunner:
    """Serves a LeRobot ACT policy (Task 3 output: models/<job>/pretrained_model).

    Returns the whole predicted chunk (100 x 14), not one action: the client decides how much
    of it to execute (Task 6/8). Uses LeRobot's own pre/post-processors, saved with the policy,
    so normalization is exactly the one used in training.
    """

    def __init__(self, pretrained_dir: str | Path, device: str = "cpu", warmup: int = 2):
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        self.device = device
        self.policy = ACTPolicy.from_pretrained(str(pretrained_dir))
        self.policy.config.device = device
        self.policy.to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, pretrained_path=str(pretrained_dir),
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.name = "act"
        self.uses_image = True
        self.chunk_size = int(self.policy.config.chunk_size)
        h, w = 480, 640
        for _ in range(warmup):
            self.predict(Observation(np.zeros(STATE_DIM, np.float32), np.zeros((h, w, 3), np.uint8)))

    @torch.inference_mode()
    def predict(self, obs: Observation) -> np.ndarray:
        if obs.image is None:
            raise ValueError("ACT needs the camera image")
        img = torch.from_numpy(obs.image.copy()).permute(2, 0, 1).float() / 255.0  # copy: decoded frames are read-only
        batch = self.pre({"observation.state": torch.from_numpy(obs.state.astype(np.float32)),
                          "observation.images.top": img})
        chunk = self.post(self.policy.predict_action_chunk(batch))
        return chunk[0].cpu().numpy().astype(np.float32)


class DummyRunner:
    """Test double: returns `chunk_size` copies of the state (+ offset), optionally slowly."""

    def __init__(self, chunk_size: int = 1, delay_s: float = 0.0, offset: float = 0.0, name: str = "dummy"):
        self.chunk_size, self.delay_s, self.offset, self.name = chunk_size, delay_s, offset, name
        self.uses_image = False

    def predict(self, obs: Observation) -> np.ndarray:
        if self.delay_s:
            time.sleep(self.delay_s)
        return np.repeat(obs.state[None, :] + self.offset, self.chunk_size, axis=0).astype(np.float32)


def create_app(runner, budget_ms: float = BUDGET_MS):
    """FastAPI app around one runner. The model is loaded ONCE (when the runner is built),
    never per request."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    class ActRequest(BaseModel):
        state: list[float]
        image_b64: str | None = None
        image_shape: list[int] | None = None

    app = FastAPI(title="bimanual-il inference")
    tracker = LatencyTracker(budget_ms=budget_ms)
    app.state.runner, app.state.tracker = runner, tracker

    @app.get("/health")
    def health():
        # uses_image: the robot sends (and renders) a camera frame only if the policy needs one.
        return {"status": "ok", "policy": runner.name, "chunk_size": runner.chunk_size,
                "uses_image": bool(getattr(runner, "uses_image", True))}

    @app.get("/stats")
    def stats():
        return tracker.summary()

    # A plain `def` (not async): FastAPI runs it in a worker thread, so a slow model call does
    # not block /health or /stats.
    @app.post("/act")
    def act(req: ActRequest):
        try:
            return handle_act(runner, tracker, req.state, req.image_b64, req.image_shape)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except RuntimeError as e:
            raise HTTPException(status_code=500, detail=str(e)) from e

    return app


def build_runner(kind: str, path: str | Path | None = None, device: str = "cpu"):
    """kind: own_mlp | own_cnn | act | dummy. Default paths match Tasks 3 and 4."""
    if kind in ("own_mlp", "own_cnn"):
        return OwnPolicyRunner(path or f"checkpoints/{kind}/best.pt", device=device)
    if kind == "act":
        if path is None:
            raise ValueError("act needs --path models/<job>/pretrained_model")
        return ACTRunner(path, device=device)
    if kind == "dummy":
        return DummyRunner()
    raise ValueError(f"unknown policy {kind!r}")
