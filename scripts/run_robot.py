"""Task 6: drive the simulated ALOHA through the deployed inference service (plumbing).

Run from the repo root, e.g.:
  python scripts/run_robot.py --policy own_mlp --episodes 3 --realtime
  python scripts/run_robot.py --policy own_cnn --episodes 3 --realtime
  python scripts/run_robot.py --policy act --path models/<job>/pretrained_model --episodes 2 --realtime
  python scripts/run_robot.py --policy own_mlp --episodes 10 --latency-ms 50     (simulated time)

What it does:
1. Starts the service from Task 5 in this process (uvicorn thread, real HTTP on localhost),
   unless --url points to one that is already running (python scripts/serve.py ...).
2. Runs episodes of AlohaTransferCube (MuJoCo) with YOUR Controller and run_episode.
   --realtime : real 50 Hz loop, requests in a background thread, wall-clock deadlines.
   otherwise  : simulated time; the answer is held back by --latency-ms of virtual time.
3. Prints per-episode results and writes reports/robot/<policy>_<mode>.json.

Seeds 0..N-1 decide the cube position (gym-aloha samples it from the seed).
"""

import argparse
import json
import socket
import time
from pathlib import Path

import numpy as np

from bimanual_il.client import (
    PERIOD_S,
    Controller,
    HttpPolicy,
    ThreadedRequester,
    VirtualRequester,
    run_episode,
    summarize,
)

ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_service(policy: str, path: str | None):
    import threading

    import uvicorn

    from bimanual_il.inference import build_runner, create_app

    t0 = time.time()
    runner = build_runner(policy, path)
    print(f"Service: loaded {runner.name} incl. warm-up in {time.time() - t0:.1f} s")
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(runner), host="127.0.0.1", port=port,
                                           log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(200):
        if server.started:
            return server, f"http://127.0.0.1:{port}"
        time.sleep(0.05)
    raise RuntimeError("service did not start")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", choices=("own_mlp", "own_cnn", "act", "dummy"))
    p.add_argument("--path", default=None, help="checkpoint (own_*) or pretrained_model dir (act)")
    p.add_argument("--url", default=None, help="use an already running service instead")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--realtime", action="store_true")
    p.add_argument("--latency-ms", type=float, default=0.0, help="simulated time only")
    p.add_argument("--timeout-ms", type=float, default=15.0)
    p.add_argument("--fallback", choices=("hold", "chunk"), default="hold")
    p.add_argument("--execute-steps", type=int, default=None, help="default: whole chunk")
    p.add_argument("--tag", default=None, help="report name suffix")
    args = p.parse_args()
    if not args.url and not args.policy:
        p.error("give --policy (starts the service here) or --url")
    if args.realtime and args.latency_ms:
        p.error("--latency-ms is for simulated time; in --realtime the latency is real")

    server = None
    url = args.url
    if url is None:
        server, url = start_service(args.policy, args.path)
    policy = HttpPolicy(url)
    execute_steps = args.execute_steps or policy.chunk_size

    from bimanual_il.sim import AlohaSim

    sim = AlohaSim()
    sim.reset(0)
    t = time.perf_counter()
    for _ in range(5):
        sim.render()
    render_ms = (time.perf_counter() - t) / 5 * 1000
    print(f"Simulator: one 480x640 camera render takes {render_ms:.1f} ms on this machine")

    if args.realtime:
        requester = ThreadedRequester(policy)
        mode = "realtime"
    else:
        requester = VirtualRequester(policy, latency_s=args.latency_ms / 1000, period_s=PERIOD_S)
        mode = f"sim{args.latency_ms:g}ms"
    controller = Controller(requester, timeout_s=args.timeout_ms / 1000, fallback=args.fallback,
                            execute_steps=execute_steps)
    print(f"Policy {policy.name} (chunk {policy.chunk_size}, image {policy.uses_image}), "
          f"mode {mode}, fallback {args.fallback}, execute {execute_steps} per answer\n")

    results = []
    try:
        for seed in range(args.seed0, args.seed0 + args.episodes):
            t = time.perf_counter()
            r = run_episode(sim, controller, seed, max_steps=args.max_steps,
                            realtime=args.realtime)
            r.renders = sim.render_count
            results.append(r)
            s = r.stats
            print(f"seed {seed:3d}: {'SUCCESS' if r.success else 'fail   '}  steps {r.steps:3d}  "
                  f"max reward {r.max_reward:.0f}  requests {s['requests']:3d}  "
                  f"missed {s['missed']:3d}  chunk-fallback {s['chunk_fallback']:3d}  "
                  f"errors {s['errors']}  overruns {r.overruns:3d}  ({time.perf_counter() - t:.1f} s)")
    finally:
        requester.close()
        policy.close()
        if server is not None:
            server.should_exit = True

    summary = summarize(results)
    tag = args.tag or (f"{mode}_{args.fallback}" + (f"_x{execute_steps}" if args.execute_steps else ""))
    report = {"policy": policy.name, "mode": mode, "fallback": args.fallback,
              "execute_steps": execute_steps, "timeout_ms": args.timeout_ms,
              "latency_ms": args.latency_ms, "render_ms": render_ms, "summary": summary,
              "episodes": [{"seed": r.seed, "success": r.success, "steps": r.steps,
                            "max_reward": r.max_reward, "overruns": r.overruns, **r.stats}
                           for r in results]}
    out = ROOT / "reports" / "robot" / f"{policy.name}_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\nsuccess {summary['successes']}/{summary['episodes']}  "
          f"mean max reward {summary['max_reward_mean']:.2f}  (4 = transferred)")
    print(f"missed deadlines (held last action): {summary['missed_rate']:.1%} of ticks, "
          f"longest hold {summary['longest_hold_ticks']} ticks "
          f"({summary['longest_hold_ticks'] * PERIOD_S * 1000:.0f} ms)")
    if args.realtime:
        tm = summary["tick_ms"]
        print(f"loop period p50 {tm['p50']:.1f} ms  p99 {tm['p99']:.1f} ms  max {tm['max']:.1f} ms  "
              f"overruns {summary['overrun_rate']:.1%} of ticks")
    print(f"Report: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
