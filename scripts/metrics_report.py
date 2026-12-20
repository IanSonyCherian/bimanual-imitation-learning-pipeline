"""Task 7: results table + time-to-validated-skill + data efficiency (plumbing).

Run from the repo root after scripts/evaluate.py for each policy:
  python scripts/metrics_report.py
  python scripts/metrics_report.py --threshold 0.3 --rule lower_bound     (the defaults)

Where the times come from:
- data ready: when configs/splits.json was first committed (Task 2: checked + split data).
- training end and training time:
    ACT: SageMaker DescribeTrainingJob (TrainingEndTime, TrainingTimeInSeconds) if your AWS
         login is still valid; otherwise the job's launch time (configs/cloud_jobs.json) and the
         time stamp of the trained model file (written on SageMaker at the end of training).
    own: reports/own_policy/<model>.json ("seconds") and the checkpoint file's time stamp.
- validated at = training end + evaluation time. The evaluations ran later (today, in whatever
  order); this asks when the skill COULD have been validated, independent of that order.
Output: reports/metrics.md and reports/metrics.json
"""

import argparse
import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

from bimanual_il.metrics import data_efficiency, is_validated, time_to_validated_skill

ROOT = Path(__file__).resolve().parents[1]


def utc_from_ts(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, UTC)


def data_ready_time() -> tuple[datetime, str]:
    out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%cI", "--",
                          "configs/splits.json"], cwd=ROOT, capture_output=True, text=True, check=False)
    lines = out.stdout.split()
    if lines:
        return datetime.fromisoformat(lines[-1]).astimezone(UTC), "first commit of configs/splits.json"
    return utc_from_ts((ROOT / "configs" / "splits.json").stat().st_mtime), "file time of configs/splits.json"


def act_training(path: str) -> tuple[datetime, float, str]:
    """(training end, training seconds, source) for a model under models/<job>/pretrained_model."""
    job = Path(path).resolve().parent.name
    try:
        from bimanual_il import aws

        cfg = json.loads((ROOT / "configs" / "aws.json").read_text())
        d = aws.describe(job, cfg.get("profile"))
        return (d["TrainingEndTime"].astimezone(UTC), float(d["TrainingTimeInSeconds"]),
                "SageMaker DescribeTrainingJob")
    except Exception as e:  # noqa: BLE001  expired login, no network, ... -> offline fallback
        reason = type(e).__name__
    model = Path(path) / "model.safetensors"
    end = utc_from_ts(model.stat().st_mtime)
    jobs = json.loads((ROOT / "configs" / "cloud_jobs.json").read_text())
    launched = next(datetime.fromisoformat(j["launched_utc"])
                    for j in jobs if j["job"] == job)
    return end, (end - launched).total_seconds(), f"launch time + model file time (AWS: {reason})"


def own_training(policy: str) -> tuple[datetime, float, str]:
    model = policy.removeprefix("own_")
    rep = json.loads((ROOT / "reports" / "own_policy" / f"{model}.json").read_text())
    end = utc_from_ts((ROOT / "checkpoints" / policy / "best.pt").stat().st_mtime)
    return end, float(rep["seconds"]), "reports/own_policy + checkpoint file time"


def who(e: dict) -> str:
    if e["reference"]:
        return "LeRobot team (reference, not mine)"
    if e["policy"] == "act":
        return "LeRobot ACT, trained by me (Task 3)"
    return "written + trained by me (Task 4)"


def fmt_h(seconds: float) -> str:
    return f"{seconds / 3600:.2f} h" if seconds >= 3600 else f"{seconds / 60:.1f} min"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--threshold", type=float, default=0.3)
    p.add_argument("--rule", choices=("lower_bound", "point"), default="lower_bound")
    args = p.parse_args()

    evals = [json.loads(f.read_text()) for f in sorted((ROOT / "reports" / "eval").glob("*.json"))]
    if not evals:
        raise SystemExit("No reports/eval/*.json yet: run scripts/evaluate.py first.")
    data_ready, ready_src = data_ready_time()

    rows, ttvs_input, notes = [], [], []
    for e in evals:
        s = e["summary"]
        train_end, train_s = None, None
        if not e["reference"]:
            train_end, train_s, src = (act_training(e["path"]) if e["policy"] == "act"
                                       else own_training(e["policy"]))
            notes.append(f"{e['name']}: training time from {src}")
            ttvs_input.append({"policy": e["name"], "summary": s,
                               "finished": train_end + timedelta(seconds=e["eval_s"]),
                               "compute_s": train_s + e["eval_s"]})
        rows.append({
            "name": e["name"], "who": who(e), "demos": e["demos"], "n": s["n"],
            "successes": s["successes"], "rate": s["rate"], "ci": [s["ci_low"], s["ci_high"]],
            "mean_max_reward": e["mean_max_reward"],
            "validated": is_validated(s, args.threshold, args.rule),
            "train_s": train_s, "eval_s": e["eval_s"],
        })

    ttvs = time_to_validated_skill(data_ready, ttvs_input, args.threshold, args.rule)
    by_name = {e["name"]: e for e in evals}
    eff = None
    if "act25" in by_name and "act50" in by_name:
        eff = data_efficiency(by_name["act25"]["summary"], by_name["act50"]["summary"],
                              by_name["act25"]["demos"], by_name["act50"]["demos"])

    ns = sorted({r["n"] for r in rows})
    n_txt = str(ns[0]) if len(ns) == 1 else "/".join(map(str, ns)) + " (differs!)"
    rule_txt = ("lower end of the 95% interval" if args.rule == "lower_bound" else "measured rate")
    lines = [
        "# Results (Task 7)", "",
        (f"Simulated ALOHA, AlohaTransferCube-v0, {n_txt} episodes per policy "
        "(same seeds for all), through the deployed inference service, no added latency."),
        f"Validated skill = {rule_txt} >= {args.threshold:.0%}.", "",
        ("| Policy | Made by | Demos | Success | Rate | 95% CI (Wilson) | Mean max reward (of 4) "
        "| Validated | Training | Evaluation |"),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['who']} | {r['demos'] if r['demos'] is not None else '-'} "
            f"| {r['successes']}/{r['n']} | {r['rate']:.0%} | {r['ci'][0]:.0%} - {r['ci'][1]:.0%} "
            f"| {r['mean_max_reward']:.2f} | {'yes' if r['validated'] else 'no'} "
            f"| {fmt_h(r['train_s']) if r['train_s'] is not None else '-'} | {fmt_h(r['eval_s'])} |")
    lines += ["", "## Time-to-validated-skill", "",
              f"Data ready: {data_ready:%Y-%m-%d %H:%M} UTC ({ready_src})."]
    if ttvs["validated"]:
        lines.append(f"First validated policy: **{ttvs['policy']}** after **{ttvs['hours']:.1f} h** "
                     f"wall clock; the pipeline itself needed {ttvs['compute_hours']:.1f} h "
                     f"(training + evaluation).")
    else:
        lines.append(f"No policy reached the threshold ({rule_txt} >= {args.threshold:.0%}).")
    if eff:
        lines += ["", "## Data efficiency (ACT, 25 vs 50 demos)", "",
                  (f"{eff['rate_small']:.0%} -> {eff['rate_large']:.0%}: gain {eff['gain']:+.0%} "
                  f"({eff['gain_per_10_demos']:+.1%} per 10 extra demos). "
                  f"95% intervals overlap: {'yes' if eff['intervals_overlap'] else 'no'} "
                  f"-> **{eff['verdict']}**."),
                  ("Both jobs had the same GPU budget (same number of training steps), so the "
                  "50-demo model saw each demo about half as often.")]
    lines += ["", "Sources of times: " + "; ".join(notes) + "."]
    text = "\n".join(lines) + "\n"

    (ROOT / "reports" / "metrics.md").write_text(text)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(
        {"threshold": args.threshold, "rule": args.rule, "data_ready_utc": data_ready.isoformat(),
         "rows": rows, "time_to_validated_skill": ttvs, "data_efficiency": eff}, indent=2,
        default=str) + "\n")
    print(text)
    print("Written: reports/metrics.md, reports/metrics.json")


if __name__ == "__main__":
    main()
