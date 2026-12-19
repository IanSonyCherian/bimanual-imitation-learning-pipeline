"""Run the Task 1 data quality check on the real dataset and write the report.

Run from the repo root:  python scripts/check_data.py
Output: reports/data_quality/report.md and report.json
"""

import argparse
import time

from bimanual_il.data_quality import check_dataset, write_report
from bimanual_il.lerobot_io import DEFAULT_REPO_ID, load_episodes


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--out", default="reports/data_quality")
    args = p.parse_args()

    t0 = time.time()
    episodes = load_episodes(args.repo_id)
    print(f"Loaded {len(episodes)} episodes in {time.time() - t0:.0f} s")

    reports = check_dataset(episodes)
    md = write_report(reports, args.out)
    bad = [r for r in reports if not r.ok]
    print(f"Flagged {len(bad)} of {len(reports)} episodes")
    for r in bad:
        for i in r.issues:
            print(f"  episode {r.index}: {i.code}: {i.message}")
    print(f"Report: {md}")


if __name__ == "__main__":
    main()
