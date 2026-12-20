"""Task 7: evaluate one policy over 50 episodes through the deployed service (plumbing).

Run from the repo root, e.g.:
  python scripts/evaluate.py --name act25 --policy act --path models/<25-demo job>/pretrained_model
  python scripts/evaluate.py --name act50 --policy act --path models/<50-demo job>/pretrained_model
  python scripts/evaluate.py --name own_mlp --policy own_mlp
  python scripts/evaluate.py --name own_cnn --policy own_cnn
  python scripts/evaluate.py --name lerobot_reference --policy act --path models/lerobot-reference --reference

How: the Task 5 service runs in this process (real HTTP), the Task 6 Controller and run_episode
drive the simulator in simulated time with NO added latency (Task 8 adds latency). ACT executes
its whole chunk before asking again, as LeRobot's own evaluation does (n_action_steps = 100).
Seeds 1000..1049 decide the cube positions: the same 50 positions for every policy, so the
policies are compared on identical tasks. (LeRobot's published evaluation of its reference
model also starts at seed 1000, see its eval_info.json.)

Output: reports/eval/<name>.json (per-episode results, timing, your success_summary).
--reference marks a model you did not train (shown in the table, excluded from
time-to-validated-skill and data efficiency).
"""

import argparse
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path

from run_robot import start_service  # same folder

from bimanual_il.client import Controller, HttpPolicy, VirtualRequester, run_episode
from bimanual_il.metrics import success_summary
from bimanual_il.sim import AlohaSim
from bimanual_il.splits import read_manifest

ROOT = Path(__file__).resolve().parents[1]


def demos_for(policy: str, path: str | None) -> int | None:
    """Demos the policy was trained on: ACT from the job name, own policies from the split."""
    if policy.startswith("own_"):
        return len(read_manifest(ROOT / "configs" / "splits.json")["own_policy"]["train"])
    m = re.search(r"act-(\d+)demos", path or "")
    return int(m.group(1)) if m else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="report name, e.g. act25")
    p.add_argument("--policy", required=True, choices=("own_mlp", "own_cnn", "act"))
    p.add_argument("--path", default=None)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed0", type=int, default=1000)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--demos", type=int, default=None, help="override the detected demo count")
    p.add_argument("--reference", action="store_true", help="a model you did not train")
    args = p.parse_args()

    server, url = start_service(args.policy, args.path)
    policy = HttpPolicy(url)
    requester = VirtualRequester(policy, latency_s=0.0)
    controller = Controller(requester, fallback="hold", execute_steps=policy.chunk_size)
    sim = AlohaSim()

    started = datetime.now(UTC)
    t0 = time.perf_counter()
    episodes = []
    try:
        for i, seed in enumerate(range(args.seed0, args.seed0 + args.episodes), 1):
            r = run_episode(sim, controller, seed, max_steps=args.max_steps, realtime=False)
            episodes.append({"seed": seed, "success": r.success, "steps": r.steps,
                             "max_reward": r.max_reward, "requests": r.stats["requests"],
                             "errors": r.stats["errors"]})
            k = sum(e["success"] for e in episodes)
            print(f"[{i:2d}/{args.episodes}] seed {seed}: {'SUCCESS' if r.success else 'fail   '} "
                  f"steps {r.steps:3d}  max reward {r.max_reward:.0f}   so far {k}/{i}  "
                  f"({time.perf_counter() - t0:.0f} s)", flush=True)
    finally:
        policy.close()
        server.should_exit = True
    eval_s = time.perf_counter() - t0

    summary = success_summary([e["success"] for e in episodes])
    report = {
        "name": args.name, "policy": args.policy, "path": args.path,
        "demos": args.demos or demos_for(args.policy, args.path), "reference": args.reference,
        "seeds": [args.seed0, args.seed0 + args.episodes - 1], "max_steps": args.max_steps,
        "started_utc": started.isoformat(), "finished_utc": datetime.now(UTC).isoformat(),
        "eval_s": eval_s, "summary": summary,
        "mean_max_reward": sum(e["max_reward"] for e in episodes) / len(episodes),
        "episodes": episodes,
    }
    out = ROOT / "reports" / "eval" / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n{args.name}: {summary['successes']}/{summary['n']} = {summary['rate']:.0%}  "
          f"95% CI [{summary['ci_low']:.0%}, {summary['ci_high']:.0%}]  ({eval_s / 60:.1f} min)")
    print(f"Report: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
