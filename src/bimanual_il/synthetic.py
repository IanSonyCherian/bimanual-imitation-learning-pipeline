"""Synthetic ALOHA-like episodes for tests. Plumbing, reused by later tasks.

Clean episodes: smooth joint trajectories (sinusoids), action leads state by 2 frames,
camera frames show two squares that move with the arms, plus sensor noise.
Corruption helpers each return a modified COPY.
"""

import copy

import numpy as np

from bimanual_il.episode import NUM_JOINTS, Episode

GRIPPERS = (6, 13)


def _trajectory(t: np.ndarray, base, amp, freq, phase) -> np.ndarray:
    return (base + amp * np.sin(2 * np.pi * freq * t[:, None] + phase)).astype(np.float32)


def make_episode(
    index: int, length: int = 400, image_hw: tuple[int, int] = (48, 64), seed: int = 0, fps: float = 50.0
) -> Episode:
    rng = np.random.default_rng(seed)
    base = rng.uniform(-0.5, 0.5, NUM_JOINTS)
    amp = rng.uniform(0.2, 0.5, NUM_JOINTS)
    freq = rng.uniform(0.15, 0.4, NUM_JOINTS)
    phase = rng.uniform(0, 2 * np.pi, NUM_JOINTS)
    for g in GRIPPERS:
        base[g], amp[g] = 0.6, 0.35
    t = np.arange(length) / fps
    state = _trajectory(t, base, amp, freq, phase) + rng.normal(0, 5e-4, (length, NUM_JOINTS))
    action = _trajectory(t + 2 / fps, base, amp, freq, phase) + rng.normal(0, 5e-4, (length, NUM_JOINTS))

    h, w = image_hw
    images = np.empty((length, h, w, 3), np.uint8)
    for k in range(length):
        img = np.full((h, w, 3), 100.0)
        for arm, col in ((0, (200, 60, 60)), (7, (60, 60, 200))):
            y = int((h - 8) * (0.5 + 0.5 * np.tanh(state[k, arm + 1])))
            x = int((w - 8) * (0.5 + 0.5 * np.tanh(state[k, arm])))
            img[y : y + 8, x : x + 8] = col
        img += rng.normal(0, 2.0, img.shape)
        images[k] = np.clip(img, 0, 255).astype(np.uint8)
    return Episode(index=index, state=state.astype(np.float32), action=action.astype(np.float32),
                   images=images, fps=fps)


def make_clean_dataset(n: int = 8, length: int = 400, seed: int = 0) -> list[Episode]:
    return [make_episode(i, length=length, seed=seed * 1000 + i) for i in range(n)]


# ---- corruption helpers (return copies) -------------------------------------


def truncate(ep: Episode, length: int) -> Episode:
    e = copy.deepcopy(ep)
    e.state, e.action, e.images = e.state[:length], e.action[:length], e.images[:length]
    return e


def inject_non_finite(ep: Episode, frame: int = 200, joint: int = 3) -> Episode:
    e = copy.deepcopy(ep)
    e.action[frame, joint] = np.nan
    e.action[frame + 1, joint] = np.inf
    return e


def inject_spike(ep: Episode, start: int = 250, n_frames: int = 5, joint: int = 9, value: float = 4.0) -> Episode:
    e = copy.deepcopy(ep)
    e.action[start : start + n_frames, joint] = value
    return e


def darken(ep: Episode, start: int = 100, n_frames: int = 40) -> Episode:
    e = copy.deepcopy(ep)
    e.images[start : start + n_frames] = (e.images[start : start + n_frames] // 20).astype(np.uint8)
    return e


def freeze_camera(ep: Episode, start: int = 100, n_frames: int = 60) -> Episode:
    e = copy.deepcopy(ep)
    e.images[start : start + n_frames] = e.images[start - 1]
    return e


def make_idle(ep: Episode, start: int = 150, n_frames: int = 150) -> Episode:
    e = copy.deepcopy(ep)
    e.action[start : start + n_frames] = e.action[start]
    return e


def make_planted_dataset(seed: int = 0) -> tuple[list[Episode], dict[int, str]]:
    """8 clean + 4 bad episodes (12 total). Returns (episodes, {episode index: expected issue code})."""
    eps = make_clean_dataset(n=12, seed=seed)
    planted = {2: "NON_FINITE", 5: "ACTION_RANGE", 7: "FROZEN_CAMERA", 10: "IDLE"}
    eps[2] = inject_non_finite(eps[2])
    eps[5] = inject_spike(eps[5])
    eps[7] = freeze_camera(eps[7])
    eps[10] = make_idle(eps[10])
    return eps, planted
