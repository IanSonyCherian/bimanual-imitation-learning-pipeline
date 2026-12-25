"""Hold vs chunk fallback under injected latency.

Run from the repo root:
  python scripts/latency_study.py --path models/<50-demo job>/pretrained_model
  python scripts/latency_study.py --path ... --episodes 30          (faster, wider intervals)

What it does:
1. Starts the inference service with ACT (real HTTP), uses the Controller from client.py.
2. For each latency (default 0, 20, 50, 100 ms + 350 ms = about the real ACT latency on a laptop CPU)
   and each fallback (hold, chunk): 50 episodes, seeds 1000..1049 (same cube positions as
   the evaluation), simulated time, so the result does not depend on how fast this laptop is.
3. ACT asks for a new chunk every --execute-steps actions (default 50 = 1 s). The evaluation used all
   100 (LeRobot's default); here the chunk must have actions LEFT while the next answer is on
   its way, otherwise "chunk" has nothing to fall back on and both fallbacks would be identical.
   At 0 ms both fallbacks behave the same (the answer is never late), so 0 ms is run once.
4. Writes reports/latency/study.json, reports/latency/fallback_vs_latency.png and prints a table.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from run_robot import start_service  # same folder

from bimanual_il.client import Controller, HttpPolicy, VirtualRequester, run_episode
from bimanual_il.latency_study import compare, latency_ticks, max_jump
from bimanual_il.metrics import success_summary
from bimanual_il.sim import AlohaSim

ROOT = Path(__file__).resolve().parents[1]


class ActionLog:
    """Wraps the simulator and keeps every commanded action (for max_jump)."""

    def __init__(self, sim):
        self.sim, self.actions = sim, []

    def reset(self, seed):
        self.actions = []
        return self.sim.reset(seed)

    def step(self, action):
        self.actions.append(np.array(action, dtype=np.float64))
        return self.sim.step(action)

    def render(self):
        return self.sim.render()


def run_cell(policy, sim, latency_ms, fallback, execute_steps, seeds, max_steps):
    controller = Controller(VirtualRequester(policy, latency_s=latency_ms / 1000),
                            fallback=fallback, execute_steps=execute_steps)
    episodes = []
    for seed in seeds:
        r = run_episode(sim, controller, seed, max_steps=max_steps, realtime=False)
        episodes.append({"seed": seed, "success": r.success, "steps": r.steps,
                         "max_reward": r.max_reward, "missed": r.stats["missed"],
                         "chunk_fallback": r.stats["chunk_fallback"],
                         "max_jump": max_jump(np.array(sim.actions))})
    s = success_summary([e["success"] for e in episodes])
    ticks = sum(e["steps"] for e in episodes)
    return {"latency_ms": latency_ms, "fallback": fallback, "summary": s,
            "missed_rate": sum(e["missed"] for e in episodes) / ticks,
            "chunk_fallback_rate": sum(e["chunk_fallback"] for e in episodes) / ticks,
            "max_jump_median": float(np.median([e["max_jump"] for e in episodes])),
            "max_jump_max": float(max(e["max_jump"] for e in episodes)),
            "episodes": episodes}


def plot(cells, latencies, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for fb, color, dx in (("hold", "#c0392b", -0.12), ("chunk", "#2471a3", 0.12)):
        rows = [cells[(lat, fb)] for lat in latencies]
        x = np.arange(len(latencies)) + dx
        rate = np.array([r["summary"]["rate"] for r in rows]) * 100
        lo = rate - np.array([r["summary"]["ci_low"] for r in rows]) * 100
        hi = np.array([r["summary"]["ci_high"] for r in rows]) * 100 - rate
        ax1.errorbar(x, rate, yerr=[lo, hi], fmt="o-", color=color, capsize=4, label=fb)
        ax2.plot(x, [r["max_jump_median"] for r in rows], "o-", color=color, label=fb)
    labels = [f"{lat:g} ms\n({latency_ticks(lat)} ticks)" for lat in latencies]
    for ax in (ax1, ax2):
        ax.set_xticks(np.arange(len(latencies)), labels)
        ax.set_xlabel("injected latency")
        ax.grid(alpha=0.3)
        ax.legend(title="fallback")
    ax1.set_ylabel("success rate, % (95% Wilson CI)")
    ax1.set_ylim(0, 100)
    ax1.set_title("Task success vs latency")
    ax2.set_ylabel("max joint jump per tick, rad (median)")
    ax2.set_title("Smoothness of the commanded motion")
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--path", required=True, help="ACT pretrained_model dir (the best one)")
    p.add_argument("--latencies", type=float, nargs="+", default=[0, 20, 50, 100, 350])
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed0", type=int, default=1000)
    p.add_argument("--execute-steps", type=int, default=50)
    p.add_argument("--max-steps", type=int, default=400)
    args = p.parse_args()

    server, url = start_service("act", args.path)
    policy = HttpPolicy(url)
    sim = ActionLog(AlohaSim())
    seeds = list(range(args.seed0, args.seed0 + args.episodes))
    latencies = sorted(args.latencies)
    cells, t0 = {}, time.perf_counter()
    try:
        for lat in latencies:
            for fb in ("hold", "chunk"):
                if lat == 0 and fb == "chunk":  # identical to hold at 0 ms (never late)
                    cells[(lat, fb)] = {**cells[(lat, "hold")], "fallback": "chunk"}
                    continue
                t = time.perf_counter()
                cells[(lat, fb)] = c = run_cell(policy, sim, lat, fb, args.execute_steps, seeds,
                                                args.max_steps)
                s = c["summary"]
                print(f"{lat:5g} ms {fb:5s}: {s['successes']:2d}/{s['n']} = {s['rate']:4.0%} "
                      f"[{s['ci_low']:.0%}, {s['ci_high']:.0%}]  held {c['missed_rate']:5.1%}  "
                      f"max jump (median) {c['max_jump_median']:.3f} rad  "
                      f"({time.perf_counter() - t:.0f} s, total {(time.perf_counter() - t0) / 60:.1f} min)",
                      flush=True)
    finally:
        policy.close()
        server.should_exit = True

    out_dir = ROOT / "reports" / "latency"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = []
    print(f"\n{'latency':>8} {'ticks':>5} | {'hold':>14} | {'chunk':>14} | winner | "
          f"jump hold / chunk (rad)")
    for lat in latencies:
        h, c = cells[(lat, "hold")], cells[(lat, "chunk")]
        win = compare(h["summary"], c["summary"])
        table.append({"latency_ms": lat, "ticks": latency_ticks(lat), "winner": win,
                      "hold_rate": h["summary"]["rate"], "chunk_rate": c["summary"]["rate"]})
        print(f"{lat:6g} ms {latency_ticks(lat):5d} | {h['summary']['rate']:5.0%} "
              f"[{h['summary']['ci_low']:.0%}-{h['summary']['ci_high']:.0%}] | "
              f"{c['summary']['rate']:5.0%} [{c['summary']['ci_low']:.0%}-{c['summary']['ci_high']:.0%}] "
              f"| {win:6s} | {h['max_jump_median']:.3f} / {c['max_jump_median']:.3f}")

    report = {"path": args.path, "execute_steps": args.execute_steps, "seeds": [seeds[0], seeds[-1]],
              "table": table,
              "cells": [{k: v for k, v in c.items()} for c in cells.values()]}
    (out_dir / "study.json").write_text(json.dumps(report, indent=2) + "\n")
    png = out_dir / "fallback_vs_latency.png"
    plot(cells, latencies, png)
    print(f"\nReport: {(out_dir / 'study.json').relative_to(ROOT)}\nPlot:   {png.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
