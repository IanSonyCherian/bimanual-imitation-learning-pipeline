"""Task 2: train/validation split BY EPISODE, plus reproducible demo subsets.

YOU implement every function marked `TODO (you)`. Everything else is plumbing.
Done when: `pytest tests/test_task2.py` passes.

Why by episode and never by frame: consecutive frames at 50 Hz are almost identical.
A random frame split puts frame 100 in train and frame 101 in validation, so the
validation loss measures memorisation of the same demo, not generalisation to a new one.
It looks great on paper and says nothing about how the robot will do.

Why fixed seeds and a saved manifest: "ACT on 25 demos" must mean the SAME 25 demos
on every machine and in every rerun, or the 25-vs-50 comparison (data efficiency)
is not reproducible.
"""

import json
from pathlib import Path

import numpy as np

from bimanual_il.data_quality import EpisodeReport

# --------------------------------------------------------------------------- #
# TODO (you)
# --------------------------------------------------------------------------- #


def usable_episodes(reports: list[EpisodeReport]) -> list[int]:
    """Episode indices that passed the Task 1 data quality check, sorted ascending.

    This is where Task 1 feeds Task 2: flagged demos never reach training.

    Hint: EpisodeReport has `.ok` and `.index`. One line.
    """
    return sorted(r.index for r in reports if r.ok)


def split_episodes(
    episode_ids: list[int], val_fraction: float = 0.1, seed: int = 0
) -> tuple[list[int], list[int]]:
    """Split episode ids into (train_ids, val_ids). Both returned sorted ascending.

    Rules:
    - Raise ValueError if fewer than 2 episodes, or val_fraction not in (0, 1).
    - n_val = round(len(ids) * val_fraction), but at least 1 and at most len(ids) - 1.
    - The result must depend only on the SET of ids and the seed, not on the input order.

    Hints:
    - Sort the ids first. Then the input order cannot matter.
    - rng = np.random.default_rng(seed); rng.permutation(...) gives a shuffled copy.
    - Convert numpy ints back to Python ints (int(x)): they go into a JSON manifest.
    """
    ids = sorted(episode_ids)                      # input order can no longer matter
    if len(ids) < 2:
        raise ValueError(f"need at least 2 episodes, got {len(ids)}")
    if not (0 < val_fraction < 1):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    n_val = round(len(ids) * val_fraction)
    n_val = min(max(n_val, 1), len(ids) - 1)       # at least 1, at most len - 1

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(ids)                # same seed + same ids -> same shuffle
    val = sorted(int(x) for x in shuffled[:n_val])
    train = sorted(int(x) for x in shuffled[n_val:])
    return train, val



def make_subset(episode_ids: list[int], n: int, seed: int = 0) -> list[int]:
    """A reproducible subset of n episode ids, sorted ascending.

    Rules:
    - Raise ValueError if n < 1 or n > len(episode_ids).
    - Same set + same seed -> same subset, whatever the input order.
    - NESTED: for the same ids and seed, make_subset(ids, 10) must be contained in
      make_subset(ids, 25). Then "25 demos" is "10 demos plus 15 more", and a data
      efficiency curve compares more data, not different data.

    Hint: shuffle once (sorted ids, fixed seed), then take the first n.
    """
    ids = sorted(episode_ids)                      # input order can no longer matter
    if not (1 <= n <= len(ids)):
        raise ValueError(f"n must be in [1, {len(ids)}], got {n}")

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(ids)                # the same order for every n
    return sorted(int(x) for x in shuffled[:n])    # first n, as plain ints, ascending



def frame_indices(episode_index_per_frame: np.ndarray, episode_ids: list[int]) -> np.ndarray:
    """Row indices of all frames that belong to the given episodes, ascending.

    episode_index_per_frame is the dataset's `episode_index` column: one entry per frame,
    e.g. [0, 0, 0, 1, 1, 2, 2, 2]. For episode_ids [0, 2] the answer is [0, 1, 2, 5, 6, 7].

    This is how the split reaches the frame-level DataLoader in Task 4: the split is
    decided per episode, then translated to frames.

    Hint: np.isin and np.flatnonzero. Return dtype int64.
    """
    mask = np.isin(episode_index_per_frame, episode_ids)   # one True/False per frame
    return np.flatnonzero(mask).astype(np.int64)           # row numbers of the Trues



# --------------------------------------------------------------------------- #
# Plumbing: manifest
# --------------------------------------------------------------------------- #


def write_manifest(path: str | Path, manifest: dict) -> Path:
    """Write the split manifest as JSON (sorted keys, so git diffs stay readable)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return path


def read_manifest(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
