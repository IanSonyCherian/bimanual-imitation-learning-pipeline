"""Task 4: your own PyTorch policy (behaviour cloning), trained on the laptop CPU.

YOU implement every part marked `TODO (you)`. Everything else is plumbing.
Done when: `pytest tests/test_task4.py` passes, then both models train on the real demos.

The task: given what the robot sees now (14 joint positions, optionally the top camera image),
predict what the human commanded now (14 joint targets). This is behaviour cloning, the
simplest form of imitation learning. ACT (Task 3) is the strong version of the same idea.

Two models:
- MLPPolicy: joints only. Fast, but blind: the cube is placed randomly in every episode, and
  14 joint angles do not say where it is.
- CNNPolicy: joints + a small camera encoder (60x80 images, CPU-friendly). It can see the cube.

Facts about the real data (measured on all 50 demos):
- left_waist barely moves: std 0.012 rad. Dividing by such a small std turns sensor noise into
  large inputs, hence Normalizer.min_std.
- For the arm joints, action(t) is almost equal to state(t) (mean difference ~0.01 rad): the
  follower arm tracks the leader closely. So "hold the current position" is a strong baseline
  for the loss, and a model can score well by copying its input. The grippers differ (0.15 and
  0.23): the command says "closed" while the cube blocks the fingers.
"""

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 30
    patience: int = 5        # stop after this many epochs without improvement
    min_delta: float = 1e-4  # an improvement must be at least this large to count
    grad_clip: float = 1.0
    seed: int = 0


# --------------------------------------------------------------------------- #
# TODO (you): normalization
# --------------------------------------------------------------------------- #


class Normalizer:
    """Per-dimension z-score: (x - mean) / std. numpy in, numpy out.

    Fit it on the TRAINING frames only. Validation frames must not influence the statistics,
    or the validation loss is no longer a measurement on unseen data (the same leakage idea
    as in Task 2). The fitted statistics are saved inside the model checkpoint, because the
    inference service (Task 5) must apply exactly the same transformation.
    """

    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    @classmethod
    def fit(cls, x: np.ndarray, min_std: float = 1e-2) -> "Normalizer":
        """Statistics over axis 0 of x (shape (N, D)). Every std below min_std is raised to min_std.

        Raise ValueError if x is not 2-D, has no rows, or contains NaN/inf.

        Hint: np.maximum(x.std(axis=0), min_std).
        """
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"x must be 2-D (N, D), got shape {x.shape}")
        if len(x) == 0:
            raise ValueError("x has no rows")
        if not np.isfinite(x).all():
            raise ValueError("x contains NaN or inf")
        mean = x.mean(axis=0)                          # (D,) one mean per dimension
        std = np.maximum(x.std(axis=0), min_std)       # (D,) floored at min_std
        return cls(mean, std)


    def normalize(self, x: np.ndarray) -> np.ndarray:
        """(x - mean) / std, float32. Works for one vector (D,) and for a batch (N, D)."""
        x = np.asarray(x, dtype=np.float32)
        return ((x - self.mean) / self.std).astype(np.float32)


    def denormalize(self, z: np.ndarray) -> np.ndarray:
        """Inverse of normalize: z * std + mean, float32."""
        z = np.asarray(z, dtype=np.float32)
        return (z * self.std + self.mean).astype(np.float32)


    # plumbing: save/load with the checkpoint
    def state_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state_dict(cls, d: dict) -> "Normalizer":
        return cls(np.array(d["mean"]), np.array(d["std"]))


# --------------------------------------------------------------------------- #
# TODO (you): dataset
# --------------------------------------------------------------------------- #


class DemoDataset(Dataset):
    """Frames of the human demos, ready for a model.

    Args:
        state, action: (N, 14) float arrays for ALL frames of the dataset.
        images: (N, H, W, 3) uint8 for all frames, or None for a joints-only model.
        indices: the frame rows that belong to this split (from splits.frame_indices).
        state_norm, action_norm: fitted Normalizers.

    Item i is frame indices[i], as a dict of float32 torch tensors:
        "state":  normalized state, shape (14,)
        "action": normalized action, shape (14,)  (the training target)
        "image":  only if images is not None: shape (3, H, W), values in [0, 1]

    Hints:
    - Keep the big arrays as they are and index them in __getitem__: copying 18,000 images
      into a new array per split doubles the memory for nothing.
    - uint8 (H, W, 3) -> float (3, H, W): torch.from_numpy(img).permute(2, 0, 1).float() / 255.
    - Image models expect channels first (C, H, W); the camera gives channels last.
    """

    def __init__(self, state, action, images, indices, state_norm: Normalizer, action_norm: Normalizer):
        self.state = state                  # the full (N, 14) arrays, not copied
        self.action = action
        self.images = images                # (N, H, W, 3) uint8, or None
        self.indices = np.asarray(indices)  # which rows belong to this split
        self.state_norm = state_norm
        self.action_norm = action_norm


    def __len__(self) -> int:
        return len(self.indices)


    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        f = int(self.indices[i])                           # item i -> frame row f
        state = self.state_norm.normalize(self.state[f])   # (14,) float32
        action = self.action_norm.normalize(self.action[f])
        item = {
            "state": torch.from_numpy(state),
            "action": torch.from_numpy(action),
        }
        if self.images is not None:
            img = torch.from_numpy(self.images[f])         # (H, W, 3) uint8
            img = img.permute(2, 0, 1)                     # (3, H, W)
            item["image"] = img.float() / 255.0            # float32, 0..1
        return item



# --------------------------------------------------------------------------- #
# TODO (you): models. forward takes the batch dict and returns (B, 14) normalized actions.
# --------------------------------------------------------------------------- #


class MLPPolicy(nn.Module):
    """Joints only: Linear(14 -> hidden), ReLU, then (depth - 1) x [Linear(hidden -> hidden), ReLU],
    then Linear(hidden -> 14). Use batch["state"] only.

    Hint: build a list of layers and wrap it in nn.Sequential(*layers).
    """

    def __init__(self, state_dim: int = 14, action_dim: int = 14, hidden: int = 256, depth: int = 2):
        super().__init__()
        layers = [nn.Linear(state_dim, hidden), nn.ReLU()]
        for _ in range(depth - 1):
            layers.append(nn.Linear(hidden, hidden))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden, action_dim))
        self.net = nn.Sequential(*layers)


    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.net(batch["state"])



class CNNPolicy(nn.Module):
    """Joints + camera. Your own small image encoder, CPU-friendly (< 1M parameters in total).

    Encoder for batch["image"] (B, 3, H, W):
        Conv2d(3 -> c1, kernel 5, stride 2, padding 2), ReLU,
        Conv2d(c1 -> c2, kernel 3, stride 2, padding 1), ReLU,
        Conv2d(c2 -> c3, kernel 3, stride 2, padding 1), ReLU,
        AdaptiveAvgPool2d((4, 4)), Flatten, Linear(c3 * 16 -> feat_dim), ReLU
    Head: concatenate the image features with batch["state"] -> MLP like MLPPolicy (2 hidden
    layers) -> action_dim.

    Hints:
    - AdaptiveAvgPool2d((4, 4)) makes the encoder work for any image size (60x80 here, other
      sizes in the tests), and keeps a coarse map of WHERE things are in the image. Pooling to
      (1, 1) would throw away the cube's position, which is the one thing the camera adds.
    - torch.cat([features, state], dim=1).
    """

    def __init__(self, state_dim: int = 14, action_dim: int = 14, hidden: int = 256,
                 channels: tuple[int, int, int] = (16, 32, 64), feat_dim: int = 64):
        super().__init__()
        c1, c2, c3 = channels
        self.encoder = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(c3 * 16, feat_dim),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(feat_dim + state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )


    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        features = self.encoder(batch["image"])
        x = torch.cat([features, batch["state"]], dim=1)
        return self.head(x)


# --------------------------------------------------------------------------- #
# TODO (you): early stopping, evaluation, training loop
# --------------------------------------------------------------------------- #


class EarlyStopping:
    """Stop when the validation loss has not improved for `patience` epochs.

    step(val_loss) is called once per epoch and returns True when training should stop.
    An epoch improves if val_loss < best - min_delta; then best and best_epoch are updated
    (epochs counted from 0) and the counter resets. Otherwise the counter goes up by one.

    Why: the training loss keeps falling while the model starts memorising the 45 training
    demos; the validation loss on the 5 unseen demos turns around. The best model is the
    one at the turning point, not the last one.
    """

    def __init__(self, patience: int = 5, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.best_epoch = -1
        self.epochs_without_improvement = 0
        self._epoch = -1

    def step(self, val_loss: float) -> bool:
        self._epoch += 1
        if val_loss < self.best - self.min_delta:
            self.best = val_loss
            self.best_epoch = self._epoch
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
        return self.epochs_without_improvement >= self.patience



def evaluate(model: nn.Module, loader: DataLoader) -> float:
    """Mean squared error per SAMPLE over the whole loader (normalized action space).

    Requirements:
    - model.eval() and torch.no_grad(): no dropout/batch-norm updates, no gradient graph.
    - Weight each batch by its size. The last batch is usually smaller; averaging the batch
      means would over-weight it.

    Hint: nn.functional.mse_loss(pred, target, reduction="sum") / (number of values) works,
    or mean per batch * batch size, summed, / total samples.
    """
    model.eval()
    total_sq_error = 0.0
    total_values = 0
    with torch.no_grad():
        for batch in loader:
            pred = model(batch)
            target = batch["action"]
            total_sq_error += nn.functional.mse_loss(pred, target, reduction="sum").item()
            total_values += target.numel()
    return total_sq_error / total_values



def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: TrainConfig,
    checkpoint_path: str | Path | None = None,
    checkpoint_meta: dict | None = None,
) -> dict:
    """Train with AdamW + MSE, validate every epoch, stop early, keep the best weights.

    Per epoch:
      1. model.train(); for each batch: zero_grad, forward, mse_loss(pred, batch["action"]),
         backward, clip_grad_norm_(cfg.grad_clip), optimizer.step(). Track the sample-weighted
         mean training loss.
      2. val = evaluate(model, val_loader)
      3. If it is a new best (EarlyStopping decides): keep a COPY of the weights
         ({k: v.detach().clone() for k, v in model.state_dict().items()}) and, if
         checkpoint_path is given, save_checkpoint(checkpoint_path, model, checkpoint_meta).
      4. Stop if EarlyStopping says so, or after cfg.max_epochs.
    At the end: load the best weights back into the model.

    Return a dict with keys:
        "train_loss": list[float] (one per epoch), "val_loss": list[float],
        "best_epoch": int, "best_val_loss": float, "stopped_early": bool, "seconds": float

    Hints:
    - set_seed(cfg.seed) first, so runs are reproducible.
    - Why a COPY: model.state_dict() returns references to the live tensors, which the next
      optimizer.step() overwrites.
    - Print one line per epoch (epoch, train loss, val loss, seconds): you will watch the CNN
      train for several minutes.
    """
    set_seed(cfg.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    stopper = EarlyStopping(patience=cfg.patience, min_delta=cfg.min_delta)
    history = {"train_loss": [], "val_loss": []}
    best_state = None
    stopped_early = False
    start = time.time()

    for epoch in range(cfg.max_epochs):
        t0 = time.time()

        # 1. one pass over the training data
        model.train()
        loss_sum = 0.0
        n_samples = 0
        for batch in train_loader:
            optimizer.zero_grad()
            pred = model(batch)
            loss = nn.functional.mse_loss(pred, batch["action"])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            n = len(batch["action"])
            loss_sum += loss.item() * n
            n_samples += n
        train_loss = loss_sum / n_samples

        # 2. measure on the unseen demos
        val_loss = evaluate(model, val_loader)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        # 3. new best? keep a copy of the weights
        stop = stopper.step(val_loss)
        if stopper.best_epoch == epoch:
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if checkpoint_path is not None:
                save_checkpoint(checkpoint_path, model, checkpoint_meta)

        print(f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}  {time.time() - t0:.1f}s", flush=True)

        # 4. stop early?
        if stop:
            stopped_early = True
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    history["best_epoch"] = stopper.best_epoch
    history["best_val_loss"] = float(stopper.best)
    history["stopped_early"] = stopped_early
    history["seconds"] = time.time() - start
    return history



# --------------------------------------------------------------------------- #
# Plumbing
# --------------------------------------------------------------------------- #


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_policy(kind: str, **kwargs) -> nn.Module:
    if kind == "mlp":
        return MLPPolicy(**kwargs)
    if kind == "cnn":
        return CNNPolicy(**kwargs)
    raise ValueError(f"unknown policy kind {kind!r} (mlp or cnn)")


def save_checkpoint(path: str | Path, model: nn.Module, meta: dict | None = None) -> Path:
    """Weights + everything needed to rebuild and use the model (kind, sizes, normalizers)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "meta": meta or {}}, path)
    return path


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    """Rebuild the model from a checkpoint written by scripts/train_policy.py. Returns (model, meta)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    model = build_policy(meta["kind"], **meta.get("model_kwargs", {}))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, meta


def config_dict(cfg: TrainConfig) -> dict:
    return asdict(cfg)

