"""Load a LeRobot dataset (v3.0 format, LeRobot 0.7.1) into Episode objects. Plumbing."""

import numpy as np

from bimanual_il.episode import Episode

DEFAULT_REPO_ID = "lerobot/aloha_sim_transfer_cube_human"
DEFAULT_IMAGE_KEY = "observation.images.top"


def load_episodes(
    repo_id: str = DEFAULT_REPO_ID,
    image_key: str = DEFAULT_IMAGE_KEY,
    image_stride: int = 8,
    episodes: list[int] | None = None,
) -> list[Episode]:
    """Download (cached in ~/.cache/huggingface) and load episodes.

    Images are downsampled by taking every `image_stride`-th pixel
    (480x640 -> 60x80 for stride 8) so all 20,000 frames fit in memory (~290 MB).
    Decoding all frames takes about 1 minute on a laptop CPU.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id, episodes=episodes)
    cols = ds.hf_dataset.with_format("numpy")[:]
    ep_col = np.asarray(cols["episode_index"])
    state_all = np.stack(cols["observation.state"]).astype(np.float32)
    action_all = np.stack(cols["action"]).astype(np.float32)

    out = []
    for ep_idx in np.unique(ep_col):
        rows = np.flatnonzero(ep_col == ep_idx)
        frames = []
        for i in rows:
            img = ds[int(i)][image_key]  # float tensor (3, H, W) in [0, 1]
            img = img[:, ::image_stride, ::image_stride]
            frames.append((img.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8))
        out.append(
            Episode(
                index=int(ep_idx),
                state=state_all[rows],
                action=action_all[rows],
                images=np.stack(frames),
                fps=float(ds.fps),
            )
        )
    return out
