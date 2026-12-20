"""Lean wrapper around gym-aloha's AlohaTransferCube-v0 (plumbing).

Why not gym.make("gym_aloha/AlohaTransferCube-v0")? Every gym-aloha step renders THREE
480x640 cameras (top, angle, front_close), although only "top" is used. Measured on a 2-core
CPU without GPU: full step 190 ms, physics alone 0.33 ms, one top-camera render 60 ms.
This wrapper steps the physics only and renders the top camera on demand, i.e. only when a
request to an image policy is actually sent. Task, physics, seeding and the success check
(reward == 4: cube held by the left gripper only, off the table) are gym-aloha's own.

Reward levels (gym-aloha TransferCubeTask): 1 right gripper touches the cube, 2 cube lifted,
3 left gripper touches it too, 4 transferred (left only, off the table) = success.
"""

import collections
import os

os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen rendering, no window needed

import numpy as np

DT = 0.02  # one control step = 20 ms = 50 Hz


class AlohaSim:
    """reset(seed) -> state; step(action) -> (state, reward); render() -> (480, 640, 3) uint8."""

    def __init__(self, height: int = 480, width: int = 640):
        from gym_aloha.env import AlohaEnv

        self._gym = AlohaEnv("transfer_cube", obs_type="pixels_agent_pos")
        self._dm = self._gym._env  # dm_control environment (physics + task)
        task = self._dm.task

        def lean_observation(physics):  # gym-aloha's observation minus the three renders
            obs = collections.OrderedDict()
            obs["qpos"] = task.get_qpos(physics)
            obs["qvel"] = task.get_qvel(physics)
            obs["env_state"] = task.get_env_state(physics)
            return obs

        task.get_observation = lean_observation
        self._gym._format_raw_obs = lambda raw: raw  # reset() would otherwise look for images
        self.height, self.width = height, width
        self.render_count = 0

    def reset(self, seed: int) -> np.ndarray:
        raw = self._gym.reset(seed=seed)[0]  # gym-aloha samples the cube pose from the seed
        self.render_count = 0
        return np.asarray(raw["qpos"], dtype=np.float32)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float]:
        ts = self._dm.step(np.asarray(action, dtype=np.float64))
        return np.asarray(ts.observation["qpos"], dtype=np.float32), float(ts.reward or 0.0)

    def render(self) -> np.ndarray:
        self.render_count += 1
        return self._dm.physics.render(height=self.height, width=self.width, camera_id="top")
