"""Task 3: launch and monitor ACT training jobs on AWS SageMaker (plumbing around your cloud.py).

Run from the repo root, after `aws login`:
  python scripts/act_cloud.py check                 # credentials, bucket, role
  python scripts/act_cloud.py probe                 # short job on the GPU: measures speed
  python scripts/act_cloud.py measure               # seconds per step + steps for the budget
  python scripts/act_cloud.py train --demos 25      # the real job (also --demos 50)
  python scripts/act_cloud.py status                # --job NAME, default: most recent job
  python scripts/act_cloud.py logs
  python scripts/act_cloud.py wait
  python scripts/act_cloud.py download              # final policy -> models/NAME/

Settings: configs/aws.json (not in git; copy configs/aws.example.json).
Measured speed: configs/act_budget.json. Launched jobs: configs/cloud_jobs.json (both in git).
"""

import argparse
import json
import sys
import tarfile
import time
from pathlib import Path

from bimanual_il import aws
from bimanual_il.cloud import (
    INSTANCE_TYPE,
    PRICE_PER_HOUR_USD,
    JobConfig,
    cost_usd,
    parse_train_log,
    seconds_per_step,
    steps_for_budget,
    training_job_request,
)
from bimanual_il.lerobot_io import DEFAULT_REPO_ID
from bimanual_il.splits import read_manifest

ROOT = Path(__file__).resolve().parents[1]
AWS_CFG = ROOT / "configs" / "aws.json"
BUDGET_FILE = ROOT / "configs" / "act_budget.json"
JOBS_FILE = ROOT / "configs" / "cloud_jobs.json"
SPLITS = ROOT / "configs" / "splits.json"

# Training hyperparameters (ACT defaults in LeRobot 0.7.1, batch size as in the original
# LeRobot config for this dataset).
BATCH_SIZE = 8
SEED = 0
PROBE_STEPS = 300
PROBE_LOG_FREQ = 25
LOG_FREQ = 200


def load_aws_cfg() -> dict:
    if not AWS_CFG.exists():
        sys.exit(f"Missing {AWS_CFG}. Copy configs/aws.example.json to configs/aws.json first.")
    return json.loads(AWS_CFG.read_text())


def episodes_for(demos: int) -> list[int]:
    subsets = read_manifest(SPLITS)["act_subsets"]
    if str(demos) not in subsets:
        sys.exit(f"No {demos}-demo subset in {SPLITS}. Available: {sorted(subsets, key=int)}")
    return subsets[str(demos)]


def launch(name: str, env: dict[str, str], max_run_s: int, use_spot: bool, tags: dict) -> None:
    cfg = load_aws_cfg()
    profile = cfg.get("profile")
    code_uri = aws.upload_code(ROOT, cfg["bucket"], f"code/{name}", profile)
    job = JobConfig(
        job_name=name,
        role_arn=aws.role_arn(cfg["role_name"], profile),
        bucket=cfg["bucket"],
        code_s3_uri=code_uri,
        env=env,
        max_run_s=max_run_s,
        use_spot=use_spot,
        tags=tags,
    )
    request = training_job_request(job)
    arn = aws.create_training_job(request, profile)
    jobs = json.loads(JOBS_FILE.read_text()) if JOBS_FILE.exists() else []
    jobs.append({"job": name, "launched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "spot": use_spot, "max_run_s": max_run_s, "env": env})
    JOBS_FILE.write_text(json.dumps(jobs, indent=2) + "\n")
    print(f"Launched {name}\n  {arn}\n  code: {code_uri}")
    print(f"Console: https://{aws.REGION}.console.aws.amazon.com/sagemaker/home?region={aws.REGION}"
          f"#/jobs/{name}")


def resolve_job(job: str | None, prefix: str = "act-", exclude: str | None = None) -> str:
    """--job if given, else the most recently launched job whose name starts with prefix."""
    if job:
        return job
    jobs = json.loads(JOBS_FILE.read_text()) if JOBS_FILE.exists() else []
    names = [j["job"] for j in jobs
             if j["job"].startswith(prefix) and not (exclude and j["job"].startswith(exclude))]
    if not names:
        sys.exit(f"No launched job starting with '{prefix}' in {JOBS_FILE.relative_to(ROOT)}; pass --job NAME.")
    print(f"(using most recent job: {names[-1]})")
    return names[-1]


def cmd_check(_args) -> None:
    cfg = load_aws_cfg()
    profile = cfg.get("profile")
    print("Identity:", aws.whoami(profile))
    print("Role:    ", aws.role_arn(cfg["role_name"], profile))
    import boto3

    boto3.Session(profile_name=profile, region_name=aws.REGION).client("s3").head_bucket(Bucket=cfg["bucket"])
    print("Bucket:  ", cfg["bucket"], "(reachable)")


def cmd_probe(args) -> None:
    name = time.strftime("act-probe-%Y%m%d-%H%M%S")
    env = {
        "DATASET_REPO_ID": DEFAULT_REPO_ID,
        "EPISODES": json.dumps(episodes_for(25)).replace(" ", ""),
        "STEPS": str(PROBE_STEPS), "BATCH_SIZE": str(BATCH_SIZE), "SEED": str(SEED),
        "LOG_FREQ": str(PROBE_LOG_FREQ), "SAVE_FREQ": str(PROBE_STEPS), "SAVE_CHECKPOINT": "false",
        "JOB_TAG": "probe",
    }
    launch(name, env, max_run_s=1800, use_spot=not args.on_demand, tags={"project": "bimanual-il", "kind": "probe"})


def cmd_measure(args) -> None:
    cfg = load_aws_cfg()
    args.job = resolve_job(args.job, prefix="act-probe-")
    events = aws.log_events(args.job, cfg.get("profile"))
    if not events:
        sys.exit("No log events yet. Wait until the job shows status 'Training', then retry.")
    records = parse_train_log(msg for _, msg in events)
    print(f"Log events: {len(events)}, training log records: {len(records)}")
    sps = seconds_per_step(records)
    first_train = next(t for t, msg in events if "step:" in msg and " loss:" in msg)
    startup_s = first_train - events[0][0]
    budget = {"job": args.job, "instance": INSTANCE_TYPE, "batch_size": BATCH_SIZE,
              "sec_per_step": round(sps, 4), "startup_s": round(startup_s, 1)}
    BUDGET_FILE.write_text(json.dumps(budget, indent=2) + "\n")
    print(f"Seconds per step (median): {sps:.4f}")
    print(f"Start-up until first training log line: {startup_s:.0f} s")
    for minutes in (30, 60, 75, 90, 120):
        try:
            steps = steps_for_budget(minutes * 60, sps, startup_s)
        except ValueError as e:
            steps = f"- ({e})"
        print(f"  budget {minutes:>3} min -> {steps} steps, max cost ${cost_usd(minutes * 60):.2f} on-demand")
    print(f"Saved: {BUDGET_FILE.relative_to(ROOT)}")


def cmd_train(args) -> None:
    if not BUDGET_FILE.exists():
        sys.exit("Run the probe and `measure` first: configs/act_budget.json is missing.")
    b = json.loads(BUDGET_FILE.read_text())
    budget_s = int(args.budget_min * 60)
    steps = steps_for_budget(budget_s, b["sec_per_step"], b["startup_s"])
    save_freq = max(1000, (steps // 5) // 1000 * 1000)  # about 5 checkpoints per job
    name = time.strftime(f"act-{args.demos}demos-%Y%m%d-%H%M%S")
    env = {
        "DATASET_REPO_ID": DEFAULT_REPO_ID,
        "EPISODES": json.dumps(episodes_for(args.demos)).replace(" ", ""),
        "STEPS": str(steps), "BATCH_SIZE": str(BATCH_SIZE), "SEED": str(SEED),
        "LOG_FREQ": str(LOG_FREQ), "SAVE_FREQ": str(save_freq), "SAVE_CHECKPOINT": "true",
        "JOB_TAG": f"act-{args.demos}demos",
    }
    print(f"{args.demos} demos, budget {args.budget_min} min -> {steps} steps, checkpoint every {save_freq}; "
          f"max cost ${cost_usd(budget_s):.2f} on-demand (${PRICE_PER_HOUR_USD}/h)")
    launch(name, env, max_run_s=budget_s, use_spot=not args.on_demand,
           tags={"project": "bimanual-il", "kind": "train", "demos": str(args.demos)})


def cmd_status(args) -> None:
    args.job = resolve_job(args.job)
    d = aws.describe(args.job, load_aws_cfg().get("profile"))
    billed = d.get("BillableTimeInSeconds") or 0
    print(f"{args.job}: {d['TrainingJobStatus']} / {d.get('SecondaryStatus')}")
    if d.get("FailureReason"):
        print("Failure:", d["FailureReason"])
    print(f"Billed so far: {billed} s (~${cost_usd(billed):.2f} at on-demand price; spot is less)")
    for m in d.get("FinalMetricDataList", []):
        print(f"  {m['MetricName']}: {m['Value']:.4f}")


def cmd_logs(args) -> None:
    args.job = resolve_job(args.job)
    events = aws.log_events(args.job, load_aws_cfg().get("profile"))
    lines = [m for _, m in events if args.all or "[bil]" in m or " loss:" in m or "Error" in m]
    print("\n".join(lines[-args.tail:]))


def cmd_wait(args) -> None:
    args.job = resolve_job(args.job)
    aws.wait_until_done(args.job, load_aws_cfg().get("profile"))
    cmd_status(args)


def cmd_download(args) -> None:
    args.job = resolve_job(args.job, prefix="act-", exclude="act-probe-")
    dest = ROOT / "models" / args.job
    tgz = aws.download_model(args.job, dest, load_aws_cfg().get("profile"))
    with tarfile.open(tgz) as t:
        t.extractall(dest, filter="data")
    print(f"Policy extracted to {dest.relative_to(ROOT)}/pretrained_model")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    s = sub.add_parser("probe")
    s.add_argument("--on-demand", action="store_true", help="do not use spot")
    s = sub.add_parser("train")
    s.add_argument("--demos", type=int, required=True, choices=(25, 50))
    s.add_argument("--budget-min", type=float, default=75)
    s.add_argument("--on-demand", action="store_true", help="do not use spot")
    help_job = "job name (default: the most recently launched job)"
    for c in ("measure", "status", "wait", "download"):
        sub.add_parser(c).add_argument("--job", help=help_job)
    s = sub.add_parser("logs")
    s.add_argument("--job", help=help_job)
    s.add_argument("--tail", type=int, default=30)
    s.add_argument("--all", action="store_true", help="every log line, not only [bil]/loss/errors")
    args = p.parse_args()
    {"check": cmd_check, "probe": cmd_probe, "measure": cmd_measure, "train": cmd_train,
     "status": cmd_status, "logs": cmd_logs, "wait": cmd_wait, "download": cmd_download}[args.cmd](args)


if __name__ == "__main__":
    main()
