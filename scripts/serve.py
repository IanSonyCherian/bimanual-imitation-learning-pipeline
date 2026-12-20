"""Task 5: run the inference service (plumbing).

Run from the repo root:
  python scripts/serve.py --policy own_cnn
  python scripts/serve.py --policy own_mlp
  python scripts/serve.py --policy act --path models/<job>/pretrained_model
Then: curl http://127.0.0.1:8000/health   (Ctrl+C stops the service)
"""

import argparse
import time

import uvicorn

from bimanual_il.inference import build_runner, create_app


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True, choices=("own_mlp", "own_cnn", "act", "dummy"))
    p.add_argument("--path", default=None, help="checkpoint (own_*) or pretrained_model dir (act)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    t0 = time.time()
    runner = build_runner(args.policy, args.path, args.device)
    print(f"Loaded {runner.name} (chunk {runner.chunk_size}) incl. warm-up in {time.time() - t0:.1f} s")
    uvicorn.run(create_app(runner), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
