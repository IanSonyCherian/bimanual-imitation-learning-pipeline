"""Task 2: build the split manifest from the Task 1 report.

Run from the repo root (after scripts/check_data.py):  python scripts/make_splits.py
Output: configs/splits.json  (commit this file: it defines the experiments)
"""

import argparse
import json
from pathlib import Path

from bimanual_il.data_quality import EpisodeReport, Issue
from bimanual_il.lerobot_io import DEFAULT_REPO_ID
from bimanual_il.splits import make_subset, split_episodes, usable_episodes, write_manifest

SEED = 0
VAL_FRACTION = 0.1
SUBSET_SIZES = (25, 50)


def load_reports(path: Path) -> list[EpisodeReport]:
    raw = json.loads(path.read_text())
    return [
        EpisodeReport(
            index=r["index"],
            length=r["length"],
            issues=[Issue(**i) for i in r["issues"]],
            action_min=r["action_min"],
            action_max=r["action_max"],
        )
        for r in raw
    ]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--report", default="reports/data_quality/report.json")
    p.add_argument("--out", default="configs/splits.json")
    args = p.parse_args()

    reports = load_reports(Path(args.report))
    usable = usable_episodes(reports)
    excluded = sorted(r.index for r in reports if not r.ok)
    train, val = split_episodes(usable, val_fraction=VAL_FRACTION, seed=SEED)

    subsets = {}
    for n in SUBSET_SIZES:
        if n <= len(usable):
            subsets[str(n)] = make_subset(usable, n, seed=SEED)
        else:
            print(f"Skipping subset {n}: only {len(usable)} usable episodes")

    manifest = {
        "dataset": DEFAULT_REPO_ID,
        "seed": SEED,
        "excluded_by_quality_check": excluded,
        # Task 4 (own policy): train on `train`, early-stop on `val`.
        "own_policy": {"val_fraction": VAL_FRACTION, "train": train, "val": val},
        # Task 3 (ACT on SageMaker): evaluated in simulation, so no validation split needed.
        "act_subsets": subsets,
    }
    out = write_manifest(args.out, manifest)
    print(f"Usable {len(usable)}, excluded {excluded}")
    print(f"Own policy: train {len(train)}, val {len(val)} -> val episodes {val}")
    for n, ids in subsets.items():
        print(f"ACT subset {n}: {len(ids)} episodes")
    print(f"Manifest: {out}")


if __name__ == "__main__":
    main()
