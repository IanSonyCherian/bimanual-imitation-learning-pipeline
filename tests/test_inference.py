"""Inference service tests. Run from the repo root: pytest tests/test_inference.py -v"""

import base64

import numpy as np
import pytest
import torch

from bimanual_il import inference as I
from bimanual_il.policy import CNNPolicy, MLPPolicy, Normalizer, save_checkpoint

RNG = np.random.default_rng(0)
STATE = RNG.normal(size=14).astype(np.float32)
FRAME = RNG.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)


# --- decode_image -------------------------------------------------------------------------------


def test_decode_roundtrip():
    b64, shape = I.encode_image(FRAME)
    img = I.decode_image(b64, shape)
    assert img.dtype == np.uint8 and img.shape == (480, 640, 3)
    np.testing.assert_array_equal(img, FRAME)


@pytest.mark.parametrize("shape", [[480, 640], [480, 640, 4], [0, 640, 3], [-480, 640, 3], [480, 640, 3, 1]])
def test_decode_rejects_bad_shape(shape):
    b64, _ = I.encode_image(FRAME)
    with pytest.raises(ValueError):
        I.decode_image(b64, shape)


def test_decode_rejects_truncated_frame():
    b64, _ = I.encode_image(FRAME[:-1])  # one row short
    with pytest.raises(ValueError):
        I.decode_image(b64, [480, 640, 3])


def test_decode_rejects_invalid_base64():
    with pytest.raises(ValueError):
        I.decode_image("not base64 !!", [1, 1, 3])


# --- parse_observation --------------------------------------------------------------------------


def test_parse_ok_with_and_without_image():
    b64, shape = I.encode_image(FRAME)
    obs = I.parse_observation(STATE.tolist(), b64, shape)
    assert obs.state.dtype == np.float32 and obs.state.shape == (14,)
    assert obs.image.shape == (480, 640, 3)
    assert I.parse_observation(STATE.tolist(), None, None).image is None


@pytest.mark.parametrize("state", [[0.0] * 13, [0.0] * 15, [0.0] * 13 + [float("nan")], [float("inf")] + [0.0] * 13])
def test_parse_rejects_bad_state(state):
    with pytest.raises(ValueError):
        I.parse_observation(state, None, None)


def test_parse_rejects_half_an_image():
    b64, shape = I.encode_image(FRAME)
    with pytest.raises(ValueError):
        I.parse_observation(STATE.tolist(), b64, None)
    with pytest.raises(ValueError):
        I.parse_observation(STATE.tolist(), None, shape)


# --- LatencyTracker -----------------------------------------------------------------------------


def test_tracker_empty_is_zero_not_nan():
    s = I.LatencyTracker().summary()
    assert s["count"] == 0
    assert all(s[k] == 0.0 for k in ("p50_ms", "p95_ms", "p99_ms", "max_ms", "over_budget_rate"))
    assert s["over_budget"] == 0


def test_tracker_values():
    t = I.LatencyTracker(budget_ms=20.0)
    for ms in range(1, 101):  # 1..100 ms
        t.record(float(ms))
    s = t.summary()
    assert s["count"] == 100
    assert s["p50_ms"] == pytest.approx(50.5)
    assert s["p95_ms"] == pytest.approx(95.05)
    assert s["max_ms"] == pytest.approx(100.0)
    assert s["over_budget"] == 80  # 21..100 are > 20
    assert s["over_budget_rate"] == pytest.approx(0.8)


def test_tracker_window_is_bounded():
    t = I.LatencyTracker(budget_ms=20.0, window=10)
    for ms in [100.0] * 50 + [1.0] * 10:
        t.record(ms)
    s = t.summary()
    assert s["count"] == 10 and s["max_ms"] == 1.0 and s["over_budget"] == 0


# --- OwnPolicyRunner ----------------------------------------------------------------------------


def _checkpoint(tmp_path, kind):
    torch.manual_seed(0)
    model = MLPPolicy() if kind == "mlp" else CNNPolicy()
    s_norm = Normalizer(RNG.normal(size=14), RNG.uniform(0.1, 1.0, size=14))
    a_norm = Normalizer(RNG.normal(size=14), RNG.uniform(0.1, 1.0, size=14))
    meta = {"kind": kind, "model_kwargs": {}, "state_norm": s_norm.state_dict(), "action_norm": a_norm.state_dict(),
            "image_hw": [60, 80] if kind == "cnn" else None, "image_stride": 8 if kind == "cnn" else None}
    path = save_checkpoint(tmp_path / f"{kind}.pt", model, meta)
    return path, model, s_norm, a_norm


def test_mlp_runner_matches_offline_model(tmp_path):
    path, model, s_norm, a_norm = _checkpoint(tmp_path, "mlp")
    runner = I.OwnPolicyRunner(path, warmup=1)
    assert runner.name == "own_mlp" and runner.chunk_size == 1 and runner.uses_image is False
    out = runner.predict(I.Observation(STATE))
    assert out.shape == (1, 14) and out.dtype == np.float32
    model.eval()
    with torch.no_grad():
        ref = model({"state": torch.from_numpy(s_norm.normalize(STATE))[None]}).numpy()
    np.testing.assert_allclose(out, a_norm.denormalize(ref), atol=1e-5)


def test_cnn_runner_downsamples_like_training(tmp_path):
    path, model, s_norm, a_norm = _checkpoint(tmp_path, "cnn")
    runner = I.OwnPolicyRunner(path, warmup=1)
    batch = runner.to_batch(I.Observation(STATE, FRAME))
    assert batch["state"].shape == (1, 14) and batch["image"].shape == (1, 3, 60, 80)
    assert batch["image"].dtype == torch.float32 and float(batch["image"].max()) <= 1.0
    expected = torch.from_numpy(FRAME[::8, ::8].copy()).permute(2, 0, 1).float()[None] / 255.0
    torch.testing.assert_close(batch["image"], expected)
    out = runner.predict(I.Observation(STATE, FRAME))
    model.eval()
    with torch.no_grad():
        ref = model({"state": torch.from_numpy(s_norm.normalize(STATE))[None], "image": expected}).numpy()
    np.testing.assert_allclose(out, a_norm.denormalize(ref), atol=1e-5)


def test_cnn_runner_rejects_missing_or_wrong_image(tmp_path):
    runner = I.OwnPolicyRunner(_checkpoint(tmp_path, "cnn")[0], warmup=0)
    with pytest.raises(ValueError):
        runner.predict(I.Observation(STATE))
    with pytest.raises(ValueError):
        runner.predict(I.Observation(STATE, FRAME[:240, :320]))  # would become 30x40


def test_runner_inference_mode_and_eval(tmp_path):
    runner = I.OwnPolicyRunner(_checkpoint(tmp_path, "cnn")[0], warmup=0)
    seen = []
    runner.model.register_forward_hook(lambda m, i, o: seen.append((m.training, torch.is_grad_enabled())))
    runner.predict(I.Observation(STATE, FRAME))
    assert seen == [(False, False)]


def test_runner_warms_up(tmp_path, monkeypatch):
    calls = []
    original = I.OwnPolicyRunner.predict
    monkeypatch.setattr(I.OwnPolicyRunner, "predict", lambda self, obs: calls.append(1) or original(self, obs))
    I.OwnPolicyRunner(_checkpoint(tmp_path, "cnn")[0], warmup=3)
    assert len(calls) == 3


# --- handle_act ---------------------------------------------------------------------------------


def test_handle_act_with_dummy():
    tracker = I.LatencyTracker()
    out = I.handle_act(I.DummyRunner(chunk_size=5, offset=1.0), tracker, STATE.tolist(), None, None)
    assert set(out) == {"actions", "policy", "inference_ms"}
    assert len(out["actions"]) == 5 and len(out["actions"][0]) == 14
    assert isinstance(out["actions"][0][0], float)
    np.testing.assert_allclose(out["actions"][0], STATE + 1.0, rtol=1e-6)
    assert out["inference_ms"] > 0 and tracker.summary()["count"] == 1


class _BadRunner:
    name, chunk_size = "bad", 1

    def __init__(self, out):
        self.out = out

    def predict(self, obs):
        return self.out


@pytest.mark.parametrize("out", [np.full((1, 14), np.nan, np.float32), np.zeros((1, 13), np.float32)])
def test_handle_act_never_returns_bad_actions(out):
    with pytest.raises(RuntimeError):
        I.handle_act(_BadRunner(out), I.LatencyTracker(), STATE.tolist(), None, None)


def test_handle_act_bad_input_is_value_error():
    with pytest.raises(ValueError):
        I.handle_act(I.DummyRunner(), I.LatencyTracker(), [0.0] * 3, None, None)


# --- the HTTP service ---------------------------------------------------------------------------


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    return TestClient(I.create_app(I.DummyRunner(chunk_size=3, name="dummy3")))


def test_service_health_and_act(client):
    assert client.get("/health").json() == {"status": "ok", "policy": "dummy3", "chunk_size": 3,
                                          "uses_image": False}
    b64, shape = I.encode_image(FRAME)
    r = client.post("/act", json={"state": STATE.tolist(), "image_b64": b64, "image_shape": shape})
    assert r.status_code == 200
    assert np.array(r.json()["actions"]).shape == (3, 14)


def test_service_bad_request_is_400_not_crash(client):
    assert client.post("/act", json={"state": [0.0] * 3}).status_code == 400
    assert client.get("/health").status_code == 200  # still alive


def test_service_nan_output_is_500():
    from fastapi.testclient import TestClient

    c = TestClient(I.create_app(_BadRunner(np.full((1, 14), np.nan, np.float32))))
    assert c.post("/act", json={"state": STATE.tolist()}).status_code == 500


def test_service_within_50hz_budget(client):
    for _ in range(50):
        client.post("/act", json={"state": STATE.tolist()})
    s = client.get("/stats").json()
    assert s["count"] == 50 and s["p95_ms"] < I.BUDGET_MS and s["over_budget"] == 0


def test_cnn_inference_within_budget(tmp_path):
    runner = I.OwnPolicyRunner(_checkpoint(tmp_path, "cnn")[0], warmup=3)
    tracker = I.LatencyTracker()
    b64, shape = I.encode_image(FRAME)
    for _ in range(30):
        I.handle_act(runner, tracker, STATE.tolist(), b64, shape)  # includes decoding the 480x640 frame
    assert tracker.summary()["p95_ms"] < I.BUDGET_MS


def test_base64_size_of_a_frame():
    # 480*640*3 bytes -> base64 is 4/3 larger: what one request carries
    assert len(base64.b64encode(FRAME.tobytes())) == 1_228_800
