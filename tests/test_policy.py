"""Own policies (MLP, CNN) tests. Run from the repo root: pytest tests/test_policy.py -v"""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from bimanual_il import policy as P
from bimanual_il.splits import frame_indices
from bimanual_il.synthetic import make_clean_dataset


@pytest.fixture(scope="module")
def data():
    eps = make_clean_dataset(n=6, length=120)  # small and fast; images 48x64
    return {
        "state": np.concatenate([e.state for e in eps]),
        "action": np.concatenate([e.action for e in eps]),
        "images": np.concatenate([e.images for e in eps]),
        "ep": np.concatenate([np.full(len(e), e.index) for e in eps]),
    }


@pytest.fixture(scope="module")
def norms(data):
    idx = frame_indices(data["ep"], [0, 1, 2, 3])
    return P.Normalizer.fit(data["state"][idx]), P.Normalizer.fit(data["action"][idx])


def _loaders(data, norms, images: bool, batch_size=32):
    s_n, a_n = norms
    imgs = data["images"] if images else None
    tr = P.DemoDataset(data["state"], data["action"], imgs, frame_indices(data["ep"], [0, 1, 2, 3]), s_n, a_n)
    va = P.DemoDataset(data["state"], data["action"], imgs, frame_indices(data["ep"], [4, 5]), s_n, a_n)
    g = torch.Generator().manual_seed(0)
    return DataLoader(tr, batch_size=batch_size, shuffle=True, generator=g), DataLoader(va, batch_size=50)


# --- Normalizer ------------------------------------------------------------------------------------


def test_normalizer_fit_values():
    x = np.array([[0.0, 10.0], [2.0, 10.0], [4.0, 10.0]])
    n = P.Normalizer.fit(x, min_std=1e-2)
    np.testing.assert_allclose(n.mean, [2.0, 10.0])
    np.testing.assert_allclose(n.std, [np.std([0, 2, 4]), 1e-2], rtol=1e-6)  # constant column -> min_std
    assert n.mean.dtype == np.float32 and n.std.dtype == np.float32


def test_normalizer_roundtrip_vector_and_batch(data):
    n = P.Normalizer.fit(data["action"])
    z = n.normalize(data["action"])
    assert z.dtype == np.float32
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-4)
    np.testing.assert_allclose(n.denormalize(z), data["action"], atol=1e-5)
    np.testing.assert_allclose(n.normalize(data["action"][7]), z[7], atol=1e-6)


@pytest.mark.parametrize("bad", [np.zeros(5), np.zeros((0, 3)), np.array([[1.0, np.nan]]),
                                 np.array([[np.inf, 1.0]])])
def test_normalizer_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        P.Normalizer.fit(bad)


def test_normalizer_state_dict_roundtrip(norms):
    s_n, _ = norms
    s2 = P.Normalizer.from_state_dict(s_n.state_dict())
    np.testing.assert_array_equal(s2.mean, s_n.mean)
    np.testing.assert_array_equal(s2.std, s_n.std)


# --- DemoDataset -------------------------------------------------------------------------------------


def test_dataset_items(data, norms):
    s_n, a_n = norms
    idx = frame_indices(data["ep"], [4, 5])
    ds = P.DemoDataset(data["state"], data["action"], data["images"], idx, s_n, a_n)
    assert len(ds) == len(idx) == 240
    item = ds[3]
    assert set(item) == {"state", "action", "image"}
    assert item["state"].shape == (14,) and item["action"].shape == (14,)
    assert item["image"].shape == (3, 48, 64)
    assert all(v.dtype == torch.float32 for v in item.values())
    assert 0.0 <= float(item["image"].min()) and float(item["image"].max()) <= 1.0


def test_dataset_maps_to_the_right_frame(data, norms):
    s_n, a_n = norms
    idx = frame_indices(data["ep"], [4, 5])
    ds = P.DemoDataset(data["state"], data["action"], data["images"], idx, s_n, a_n)
    f = idx[10]
    np.testing.assert_allclose(ds[10]["state"].numpy(), s_n.normalize(data["state"][f]), atol=1e-6)
    np.testing.assert_allclose(ds[10]["action"].numpy(), a_n.normalize(data["action"][f]), atol=1e-6)
    np.testing.assert_allclose(ds[10]["image"].numpy(), data["images"][f].transpose(2, 0, 1) / 255.0, atol=1e-6)


def test_dataset_without_images(data, norms):
    s_n, a_n = norms
    ds = P.DemoDataset(data["state"], data["action"], None, np.arange(5), s_n, a_n)
    assert set(ds[0]) == {"state", "action"}


# --- models --------------------------------------------------------------------------------------------


def _batch(b=4, h=48, w=64):
    return {"state": torch.randn(b, 14), "image": torch.rand(b, 3, h, w)}


def test_mlp_shape_and_layers():
    m = P.MLPPolicy(hidden=32, depth=3)
    assert m(_batch()).shape == (4, 14)
    linears = [x for x in m.modules() if isinstance(x, torch.nn.Linear)]
    assert len(linears) == 4  # 14->32, 32->32, 32->32, 32->14


def test_mlp_ignores_image():
    m = P.MLPPolicy()
    b = _batch()
    out1 = m(b)
    b["image"] = torch.rand_like(b["image"])
    torch.testing.assert_close(m(b), out1)


@pytest.mark.parametrize("hw", [(48, 64), (60, 80)])
def test_cnn_shape_any_image_size(hw):
    m = P.CNNPolicy()
    assert m(_batch(h=hw[0], w=hw[1])).shape == (4, 14)


def test_cnn_is_cpu_friendly():
    assert sum(p.numel() for p in P.CNNPolicy().parameters()) < 1_000_000


def test_cnn_uses_the_image():
    torch.manual_seed(0)
    m = P.CNNPolicy()
    b = _batch()
    m(b).pow(2).mean().backward()
    convs = [x for x in m.modules() if isinstance(x, torch.nn.Conv2d)]
    assert len(convs) == 3
    assert convs[0].weight.grad is not None and convs[0].weight.grad.abs().sum() > 0
    b2 = dict(b, image=torch.rand_like(b["image"]))
    assert not torch.allclose(m(b), m(b2))


# --- EarlyStopping ----------------------------------------------------------------------------------------


def test_early_stopping_sequence():
    es = P.EarlyStopping(patience=2, min_delta=0.01)
    stops = [es.step(v) for v in (1.0, 0.8, 0.795, 0.79, 0.7, 0.71, 0.72)]
    # 0.795 and 0.79 do not beat 0.8 by more than 0.01 -> stop after the 2nd of them
    assert stops == [False, False, False, True, False, False, True]
    assert es.best == pytest.approx(0.7) and es.best_epoch == 4


def test_early_stopping_counts_from_zero():
    es = P.EarlyStopping(patience=3)
    es.step(5.0)
    assert es.best_epoch == 0 and es.epochs_without_improvement == 0


# --- evaluate ------------------------------------------------------------------------------------------------


class _Probe(torch.nn.Module):
    """Predicts zeros; records whether it was called in eval mode without gradients."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.seen = []

    def forward(self, batch):
        self.seen.append((self.training, torch.is_grad_enabled()))
        return torch.zeros_like(batch["action"]) + 0 * self.w


def test_evaluate_weights_by_samples():
    actions = torch.tensor([[1.0] * 14, [1.0] * 14, [4.0] * 14])  # per-sample MSE vs 0: 1, 1, 16
    ds = [{"state": torch.zeros(14), "action": a} for a in actions]
    m = _Probe()
    loss = P.evaluate(m, DataLoader(ds, batch_size=2))  # batches: [1, 1] and [16]
    assert loss == pytest.approx(6.0)  # (1 + 1 + 16) / 3, not (1 + 16) / 2
    assert m.seen and all(mode == (False, False) for mode in m.seen)


# --- train ---------------------------------------------------------------------------------------------------


def test_train_mlp_learns(data, norms, tmp_path):
    tr, va = _loaders(data, norms, images=False)
    model = P.MLPPolicy()
    before = P.evaluate(model, va)
    hist = P.train(model, tr, va, P.TrainConfig(max_epochs=15, lr=3e-3), checkpoint_path=tmp_path / "best.pt",
                   checkpoint_meta={"kind": "mlp", "model_kwargs": {}})
    assert set(hist) >= {"train_loss", "val_loss", "best_epoch", "best_val_loss", "stopped_early", "seconds"}
    assert len(hist["train_loss"]) == len(hist["val_loss"]) >= 1
    assert hist["best_val_loss"] < 0.5 * before
    assert hist["best_val_loss"] == pytest.approx(min(hist["val_loss"]))
    # the best weights are restored at the end ...
    assert P.evaluate(model, va) == pytest.approx(hist["best_val_loss"], rel=1e-5)
    # ... and the checkpoint on disk holds them too
    reloaded, meta = P.load_checkpoint(tmp_path / "best.pt")
    assert meta["kind"] == "mlp"
    assert P.evaluate(reloaded, va) == pytest.approx(hist["best_val_loss"], rel=1e-5)


def test_train_stops_early_when_nothing_improves(data, norms):
    tr, va = _loaders(data, norms, images=False)
    hist = P.train(P.MLPPolicy(), tr, va, P.TrainConfig(max_epochs=20, lr=0.0, patience=2))
    assert hist["stopped_early"] is True
    assert len(hist["val_loss"]) == 3 and hist["best_epoch"] == 0


def test_train_is_reproducible(data, norms):
    runs = []
    for _ in range(2):
        tr, va = _loaders(data, norms, images=False)
        P.set_seed(0)  # same initial weights
        runs.append(P.train(P.MLPPolicy(), tr, va, P.TrainConfig(max_epochs=2))["val_loss"])
    assert runs[0] == pytest.approx(runs[1])


def test_train_cnn_runs(data, norms):
    tr, va = _loaders(data, norms, images=True)
    hist = P.train(P.CNNPolicy(), tr, va, P.TrainConfig(max_epochs=2))
    assert len(hist["val_loss"]) == 2 and np.isfinite(hist["best_val_loss"])
