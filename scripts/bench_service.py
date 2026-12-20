"""Task 5: benchmark the service over real HTTP, with real validation frames (plumbing).

Run from the repo root:
  python scripts/bench_service.py --policy own_cnn
  python scripts/bench_service.py --policy own_mlp
  python scripts/bench_service.py --policy act --path models/<job>/pretrained_model --requests 30

What it does:
1. Starts the service in this process (uvicorn in a background thread, real HTTP on localhost).
2. Sends validation frames as a robot would: full 480x640 image + 14 joints, one request at a time.
3. Reports client round-trip and server inference latency against the 20 ms budget.
4. Parity check: compares every answer with the model's offline prediction for the same frame.
   They must match: if they do not, serving preprocesses differently than training did.

Frames: the image cache holds 60x80 frames (every 8th pixel). They are blown up to 480x640 by
repeating each pixel 8x8, so the service's own downsampling gives back exactly the cached frame.
Output: reports/service/<policy>.json
"""

import argparse
import json
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import uvicorn

from bimanual_il.inference import BUDGET_MS, Observation, build_runner, create_app, encode_image
from bimanual_il.splits import frame_indices, read_manifest

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "aloha_top_60x80.npz"


def start_server(app, port: int) -> uvicorn.Server:
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(200):
        if server.started:
            return server
        time.sleep(0.05)
    raise RuntimeError("service did not start")


def pct(values, q) -> float:
    return float(np.percentile(values, q))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True, choices=("own_mlp", "own_cnn", "act", "dummy"))
    p.add_argument("--path", default=None)
    p.add_argument("--requests", type=int, default=500)
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    with np.load(CACHE) as z:
        state, images, ep = z["state"], z["images"], z["episode_index"]
    val = frame_indices(ep, read_manifest(ROOT / "configs" / "splits.json")["own_policy"]["val"])
    rng = np.random.default_rng(0)
    frames = rng.choice(val, size=args.requests, replace=True)

    t0 = time.time()
    runner = build_runner(args.policy, args.path)
    print(f"Loaded {runner.name} incl. warm-up in {time.time() - t0:.1f} s")
    server = start_server(create_app(runner), args.port)

    url = f"http://127.0.0.1:{args.port}"
    rtt, srv, parity, req_bytes = [], [], [], 0
    with httpx.Client(base_url=url, timeout=10.0) as client:
        assert client.get("/health").json()["status"] == "ok"
        for f in frames:
            full = np.repeat(np.repeat(images[f], 8, axis=0), 8, axis=1)  # 60x80 -> 480x640
            b64, shape = encode_image(full)
            body = {"state": state[f].tolist(), "image_b64": b64, "image_shape": shape}
            t = time.perf_counter()
            r = client.post("/act", json=body)
            rtt.append((time.perf_counter() - t) * 1000)
            r.raise_for_status()
            out = r.json()
            srv.append(out["inference_ms"])
            offline = runner.predict(Observation(state[f].astype(np.float32), full))
            parity.append(float(np.abs(np.array(out["actions"], np.float32) - offline).max()))
            req_bytes = len(r.request.content)
        stats = client.get("/stats").json()
    server.should_exit = True

    report = {
        "policy": runner.name, "chunk_size": runner.chunk_size, "requests": len(frames),
        "request_kb": round(req_bytes / 1024, 1), "budget_ms": BUDGET_MS,
        "client_roundtrip_ms": {"p50": pct(rtt, 50), "p95": pct(rtt, 95), "p99": pct(rtt, 99), "max": max(rtt)},
        "server_inference_ms": {"p50": pct(srv, 50), "p95": pct(srv, 95), "p99": pct(srv, 99), "max": max(srv)},
        "roundtrip_over_budget_rate": float(np.mean(np.array(rtt) > BUDGET_MS)),
        "server_stats": stats,
        "parity_max_abs_diff": max(parity),
    }
    out_path = ROOT / "reports" / "service" / f"{runner.name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n=== {runner.name}: {len(frames)} requests, {report['request_kb']} KB each ===")
    print(f"server inference  p50 {pct(srv, 50):6.2f} ms   p95 {pct(srv, 95):6.2f} ms   p99 {pct(srv, 99):6.2f} ms")
    print(f"client round trip p50 {pct(rtt, 50):6.2f} ms   p95 {pct(rtt, 95):6.2f} ms   p99 {pct(rtt, 99):6.2f} ms")
    print(f"round trips over the {BUDGET_MS:.0f} ms budget: {report['roundtrip_over_budget_rate']:.1%}")
    if runner.chunk_size > 1:
        print(f"(one answer = {runner.chunk_size} actions = {runner.chunk_size / 50:.1f} s of motion at 50 Hz)")
    print(f"parity with offline prediction: max |diff| {max(parity):.2e} (must be ~0)")
    print(f"Report: {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
