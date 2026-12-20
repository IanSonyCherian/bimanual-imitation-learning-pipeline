"""Record one episode as a video, to SEE what the robot does (plumbing).

Run from the repo root, e.g.:
  python scripts/record_episode.py --policy act --path models/<job>/pretrained_model --seed 0
  python scripts/record_episode.py --policy own_cnn --seed 0
Then open the video:  xdg-open reports/videos/<policy>_seed0.mp4

Why a video and no live window: the simulator renders offscreen (MUJOCO_GL=egl), which works
on any machine without a display setup. The episode runs in simulated time (same Controller
and run_episode as Task 6), one frame per control step, and the video plays at 50 fps = real
speed. --gif also writes a small GIF (for the README later).
"""

import argparse
import time
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw
from run_robot import start_service  # same folder

from bimanual_il.client import Controller, HttpPolicy, VirtualRequester, run_episode
from bimanual_il.sim import AlohaSim

ROOT = Path(__file__).resolve().parents[1]


class RecordingSim:
    """Wraps AlohaSim: after every step, renders the top camera and keeps the frame."""

    def __init__(self, sim: AlohaSim, label: str):
        self.sim, self.label, self.frames = sim, label, []
        self._k, self._best = 0, 0.0

    def reset(self, seed):
        self.frames, self._k, self._best = [], 0, 0.0
        state = self.sim.reset(seed)
        self._keep(self.sim.render(), 0.0)
        return state

    def step(self, action):
        state, reward = self.sim.step(action)
        self._k += 1
        self._keep(self.sim.render(), reward)
        return state, reward

    def render(self):  # what the policy sees (not recorded twice)
        return self.sim.render()

    @property
    def render_count(self):
        return self.sim.render_count

    def _keep(self, frame, reward):
        self._best = max(self._best, reward)
        img = Image.fromarray(frame)
        ImageDraw.Draw(img).text(
            (10, 8), f"{self.label} | step {self._k:3d} | t {self._k * 0.02:4.1f} s | "
            f"reward {reward:.0f} (best {self._best:.0f}/4)", fill=(255, 255, 255))
        self.frames.append(np.asarray(img))


def write_mp4(frames, path: Path, fps: int = 50) -> None:
    out = av.open(str(path), "w")
    stream = out.add_stream("libx264", rate=fps)
    stream.height, stream.width = frames[0].shape[:2]
    stream.pix_fmt = "yuv420p"
    for f in frames:
        for packet in stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
            out.mux(packet)
    for packet in stream.encode():
        out.mux(packet)
    out.close()


def write_gif(frames, path: Path, every: int = 2, scale: int = 2) -> None:
    imgs = [Image.fromarray(f[::scale, ::scale]) for f in frames[::every]]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=20 * every, loop=0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True, choices=("own_mlp", "own_cnn", "act", "dummy"))
    p.add_argument("--path", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--latency-ms", type=float, default=0.0)
    p.add_argument("--fallback", choices=("hold", "chunk"), default="hold")
    p.add_argument("--execute-steps", type=int, default=None)
    p.add_argument("--gif", action="store_true")
    args = p.parse_args()

    server, url = start_service(args.policy, args.path)
    policy = HttpPolicy(url)
    requester = VirtualRequester(policy, latency_s=args.latency_ms / 1000)
    controller = Controller(requester, fallback=args.fallback,
                            execute_steps=args.execute_steps or policy.chunk_size)
    sim = RecordingSim(AlohaSim(), label=f"{policy.name} | seed {args.seed}")

    t = time.perf_counter()
    try:
        r = run_episode(sim, controller, args.seed, max_steps=args.max_steps, realtime=False)
    finally:
        policy.close()
        server.should_exit = True
    print(f"{policy.name} seed {args.seed}: {'SUCCESS' if r.success else 'fail'}, "
          f"{r.steps} steps, max reward {r.max_reward:.0f} ({time.perf_counter() - t:.0f} s)")

    out_dir = ROOT / "reports" / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4 = out_dir / f"{policy.name}_seed{args.seed}.mp4"
    write_mp4(sim.frames, mp4)
    print(f"Video: {mp4.relative_to(ROOT)}  ({len(sim.frames)} frames, {len(sim.frames) / 50:.1f} s)")
    if args.gif:
        gif = mp4.with_suffix(".gif")
        write_gif(sim.frames, gif)
        print(f"GIF:   {gif.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
