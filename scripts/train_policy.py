"""Task 4: train your own policy on the real human demos, on the laptop CPU (plumbing).

Run from the repo root:
  python scripts/train_policy.py --model mlp
  python scripts/train_policy.py --model cnn

First run: decodes all 20,000 frames once (about 1 minute) into data/aloha_top_60x80.npz
(about 300 MB, not in git). Later runs load that file in seconds.

Output:
  checkpoints/own_<model>/best.pt    weights + normalizers + settings (used by Task 5)
  reports/own_policy/<model>.json   losses, baselines, error in radians, CPU inference time
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from bimanual_il.episode import JOINT_NAMES
from bimanual_il.policy import (
    DemoDataset,
    Normalizer,
    TrainConfig,
    build_policy,
    config_dict,
    set_seed,
    train,
)
from bimanual_il.splits import frame_indices, read_manifest

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "aloha_top_60x80.npz"
IMAGE_STRIDE = 8  # 480x640 -> 60x80


def load_cache() -> dict[str, np.ndarray]:
    if not CACHE.exists():
        from bimanual_il.lerobot_io import load_episodes

        print("Building the image cache (once, about 1 minute) ...", flush=True)
        eps = load_episodes(image_stride=IMAGE_STRIDE)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            CACHE,
            state=np.concatenate([e.state for e in eps]),
            action=np.concatenate([e.action for e in eps]),
            images=np.concatenate([e.images for e in eps]),
            episode_index=np.concatenate([np.full(len(e), e.index) for e in eps]),
        )
    with np.load(CACHE) as z:
        return {k: z[k] for k in z.files}


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


@torch.no_grad()
def predict_all(model, loader) -> np.ndarray:
    model.eval()
    return np.concatenate([model(b).numpy() for b in loader])


@torch.no_grad()
def cpu_inference_ms(model, sample: dict, n: int = 200) -> float:
    model.eval()
    batch = {k: v.unsqueeze(0) for k, v in sample.items() if k != "action"}
    for _ in range(10):
        model(batch)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        model(batch)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=("mlp", "cnn"), required=True)
    p.add_argument("--max-epochs", type=int, default=TrainConfig.max_epochs)
    args = p.parse_args()
    cfg = TrainConfig(max_epochs=args.max_epochs)

    data = load_cache()
    split = read_manifest(ROOT / "configs" / "splits.json")["own_policy"]
    f_train = frame_indices(data["episode_index"], split["train"])
    f_val = frame_indices(data["episode_index"], split["val"])
    print(f"Frames: train {len(f_train)} ({len(split['train'])} demos), val {len(f_val)} "
          f"(demos {split['val']})")

    state_norm = Normalizer.fit(data["state"][f_train])
    action_norm = Normalizer.fit(data["action"][f_train])
    images = data["images"] if args.model == "cnn" else None
    ds_train = DemoDataset(data["state"], data["action"], images, f_train, state_norm, action_norm)
    ds_val = DemoDataset(data["state"], data["action"], images, f_val, state_norm, action_norm)
    g = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(ds_train, batch_size=cfg.batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(ds_val, batch_size=256, shuffle=False)

    # Baselines in the same normalized action space as the model's validation loss.
    a_val = action_norm.normalize(data["action"][f_val])
    base_mean = mse(a_val, np.zeros_like(a_val))  # always predict the training mean
    base_hold = mse(a_val, action_norm.normalize(data["state"][f_val]))  # "action = current state"
    print(f"Baselines (val MSE): predict mean {base_mean:.4f} | hold current position {base_hold:.4f}")

    set_seed(cfg.seed)  # BEFORE building the model: the initial weights come from this seed
    model = build_policy(args.model)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model {args.model}: {n_params:,} parameters")
    meta = {
        "kind": args.model,
        "model_kwargs": {},
        "state_norm": state_norm.state_dict(),
        "action_norm": action_norm.state_dict(),
        "image_hw": list(data["images"].shape[1:3]) if images is not None else None,
        "image_stride": IMAGE_STRIDE if images is not None else None,
        "train_episodes": split["train"],
        "val_episodes": split["val"],
        "config": config_dict(cfg),
    }
    ckpt_path = ROOT / "checkpoints" / f"own_{args.model}" / "best.pt"
    hist = train(model, train_loader, val_loader, cfg, checkpoint_path=ckpt_path, checkpoint_meta=meta)

    pred = action_norm.denormalize(predict_all(model, val_loader))
    err = np.abs(pred - data["action"][f_val]).mean(axis=0)
    infer_ms = cpu_inference_ms(model, ds_val[0])
    report = {
        "model": args.model, "parameters": n_params, **hist,
        "baseline_val_mse": {"predict_mean": base_mean, "hold_current_position": base_hold},
        "val_mae_rad_mean": float(err.mean()),
        "val_mae_per_joint": dict(zip(JOINT_NAMES, map(float, err))),
        "cpu_inference_ms_batch1": infer_ms,
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
    }
    out = ROOT / "reports" / "own_policy" / f"{args.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")

    print("\n=== Result ===")
    print(f"best val MSE {hist['best_val_loss']:.4f} at epoch {hist['best_epoch']} "
          f"(baselines: mean {base_mean:.4f}, hold {base_hold:.4f})")
    print(f"val mean abs error {err.mean():.4f} (joints in rad; grippers in their own unit) | "
          f"worst: {JOINT_NAMES[int(err.argmax())]} {err.max():.4f}")
    print(f"training {hist['seconds']:.0f} s, {len(hist['val_loss'])} epochs, early stop: {hist['stopped_early']}")
    print(f"CPU inference, 1 observation: {infer_ms:.2f} ms (Task 5 budget: 20 ms per control step)")
    print(f"Checkpoint: {ckpt_path.relative_to(ROOT)} | Report: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
