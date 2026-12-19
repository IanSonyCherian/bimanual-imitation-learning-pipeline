"""In-memory representation of one teleoperation episode. Shared by all tasks."""

from dataclasses import dataclass

import numpy as np

JOINT_NAMES = [
    "left_waist", "left_shoulder", "left_elbow", "left_forearm_roll",
    "left_wrist_angle", "left_wrist_rotate", "left_gripper",
    "right_waist", "right_shoulder", "right_elbow", "right_forearm_roll",
    "right_wrist_angle", "right_wrist_rotate", "right_gripper",
]
NUM_JOINTS = len(JOINT_NAMES)  # 14 = 2 arms x (6 joints + gripper)


@dataclass
class Episode:
    """One human demonstration.

    Attributes:
        index:  episode index in the source dataset.
        state:  (T, 14) float32, measured joint positions (observation.state).
        action: (T, 14) float32, commanded joint positions (what the human did).
        images: (T, H, W, 3) uint8, top camera frames (possibly downsampled).
        fps:    recording rate in Hz.
    """

    index: int
    state: np.ndarray
    action: np.ndarray
    images: np.ndarray
    fps: float = 50.0

    def __len__(self) -> int:
        return int(self.action.shape[0])
