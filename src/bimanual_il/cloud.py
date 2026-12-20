"""Task 3: cloud training of ACT on AWS SageMaker, on a measured GPU budget.

YOU implement every function marked `TODO (you)`. Everything else is plumbing.
Done when: `pytest tests/test_task3.py` passes, then both training jobs run in AWS.

Stdlib only (no numpy, no boto3): this module also runs INSIDE the training container,
where it finds the checkpoint to resume from after a spot interruption.

Facts this module relies on (checked against LeRobot 0.7.1 before writing it):
- A lerobot-train log line looks like
  "... step:12K smpl:96K ep:240 epch:6.00 loss:0.412 grdn:21.3 lr:1.0e-05 data_s:0.004
   prep_s:0.026 updt_s:0.162 step_s:0.170 smp/s:47 l1_loss:0.090 kld_loss:0.032"
  step/smpl/ep are rounded with K/M suffixes ("12K"), so they are NOT exact.
- Checkpoints are folders <output_dir>/checkpoints/000015/ with
  pretrained_model/train_config.json and training_state/training_step.json, plus a
  "last" symlink (which may not survive a sync to S3).
"""

import re
import statistics
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

# ---- facts about the AWS setup (Stockholm, Free plan) -----------------------------
REGION = "eu-north-1"
# AWS Deep Learning Container, PyTorch 2.9 training, Python 3.12, CUDA 13.0, for SageMaker.
# Registry account and tag checked against AWS's own SDK image config and the public ECR tag list.
TRAINING_IMAGE = (
    "763104351884.dkr.ecr.eu-north-1.amazonaws.com/"
    "pytorch-training:2.9.0-gpu-py312-cu130-ubuntu22.04-sagemaker"
)
INSTANCE_TYPE = "ml.g5.xlarge"  # 1x NVIDIA A10G (24 GB), 4 vCPU, 16 GB RAM
PRICE_PER_HOUR_USD = 1.494  # on-demand SageMaker training price, eu-north-1 (AWS price list, Dec 2026)
CONTAINER_CODE_DIR = "/opt/ml/input/data/code"  # where SageMaker puts the "code" channel
CONTAINER_CHECKPOINT_DIR = "/opt/ml/checkpoints"  # synced to S3 continuously by SageMaker

# Regexes SageMaker applies to the job's log to draw metric charts in the console.
METRIC_DEFINITIONS = [
    {"Name": "train:loss", "Regex": r" loss:([0-9.eE+-]+)"},
    {"Name": "train:step_s", "Regex": r" step_s:([0-9.eE+-]+)"},
]


@dataclass
class JobConfig:
    """Everything needed to describe one training job. Filled by scripts/act_cloud.py."""

    job_name: str            # unique, <= 63 chars, letters/digits/hyphens
    role_arn: str            # IAM role SageMaker assumes (S3, logs, ECR pull)
    bucket: str              # S3 bucket for code, checkpoints and the final model
    code_s3_uri: str         # s3://<bucket>/code/<job_name>/  (uploaded before launch)
    env: dict[str, str]      # parameters for cloud/sm_train.sh (episodes, steps, ...)
    max_run_s: int           # hard limit on billed training time
    use_spot: bool = True
    spot_wait_s: int = 3600  # extra time allowed to WAIT for spot capacity / after interruptions
    instance_type: str = INSTANCE_TYPE
    image_uri: str = TRAINING_IMAGE
    volume_gb: int = 50
    tags: dict[str, str] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# TODO (you): read the training log
# --------------------------------------------------------------------------- #


def parse_big_number(text: str) -> float:
    """Undo LeRobot's number formatting: "950" -> 950.0, "12K" -> 12000.0, "1.5M" -> 1.5e6.

    Suffixes: K = 1e3, M = 1e6, B = 1e9. Raise ValueError on anything else ("abc", "").

    Hint: look at the last character; float() handles the rest.
    """
    if not text:
        raise ValueError("empty string")
    scale = {"K": 1e3, "M": 1e6, "B": 1e9}
    last = text[-1]                              # the last character
    if last in scale:
        return float(text[:-1]) * scale[last]    # number part times the multiplier
    return float(text)                           # no suffix: a plain number



def parse_train_log(lines: Iterable[str]) -> list[dict[str, float]]:
    """Extract one record per lerobot-train log line that contains BOTH "step:" and " loss:".

    Each record has the keys: step, loss, lr, data_s, updt_s, step_s (all floats).
    "step" is read with parse_big_number (so it is approximate above 1000).
    Lines without those fields (progress bars, warnings, pip output) are skipped.

    Hints:
    - The fields are "key:value" tokens separated by spaces: line.split().
    - Careful: "l1_loss:0.090" and "kld_loss:0.032" also end in "loss". Match the
      token key exactly ("loss"), not with endswith or `in`.
    - A missing key in a matching line is a format change: raise KeyError, do not guess.
    """
    records = []
    for line in lines:
        fields = {}
        for token in line.split():                  # the line cut at spaces
            key, sep, value = token.partition(":")  # "loss:39.594" -> "loss", ":", "39.594"
            if sep:                                 # only tokens that had a ":"
                fields[key] = value
        if "step" not in fields or "loss" not in fields:
            continue                                # not a training line: skip it
        records.append({
            "step": parse_big_number(fields["step"]),
            "loss": float(fields["loss"]),
            "lr": float(fields["lr"]),
            "data_s": float(fields["data_s"]),
            "updt_s": float(fields["updt_s"]),
            "step_s": float(fields["step_s"]),
        })
    return records



def seconds_per_step(records: list[dict[str, float]], skip_first: int = 1) -> float:
    """Typical wall time of one training step on this machine: the MEDIAN of step_s,
    after dropping the first `skip_first` records.

    Raise ValueError if no records are left.

    Why skip and why median: the first logged interval includes CUDA start-up, the first
    dataloader fill and cuDNN autotuning (on the laptop CPU run it was 15 s vs 5 s).
    Later, a single slow interval (a checkpoint save, a slow S3 sync) must not move the
    estimate. The median ignores both; the mean does not.

    Hint: statistics.median.
    """
    times = [r["step_s"] for r in records[skip_first:]]
    if not times:
        raise ValueError(f"no records left after skipping the first {skip_first}")
    return float(statistics.median(times))



# --------------------------------------------------------------------------- #
# TODO (you): budget
# --------------------------------------------------------------------------- #


def steps_for_budget(
    budget_s: float,
    sec_per_step: float,
    startup_s: float,
    safety: float = 0.9,
    round_to: int = 1000,
) -> int:
    """How many training steps fit into a GPU-time budget.

    steps = (budget_s - startup_s) * safety / sec_per_step, rounded DOWN to a multiple
    of round_to (so checkpoints every round_to steps line up with the end).

    Raise ValueError if sec_per_step <= 0, if safety is not in (0, 1], or if the result
    is less than round_to (the budget does not even cover start-up plus one block).

    Why startup_s: every job first pulls the container and installs LeRobot (minutes),
    billed but not training. Why safety: if the job hits max_run_s it is killed, and the
    last minutes after the last checkpoint are lost.
    """
    if sec_per_step <= 0:
        raise ValueError(f"sec_per_step must be > 0, got {sec_per_step}")
    if not (0 < safety <= 1):
        raise ValueError(f"safety must be in (0, 1], got {safety}")

    usable_s = (budget_s - startup_s) * safety     # seconds actually spent training
    raw_steps = usable_s / sec_per_step            # e.g. 18900.0
    blocks = int(raw_steps // round_to)            # whole blocks only: 18
    steps = blocks * round_to                      # 18000

    if steps < round_to:
        raise ValueError(f"budget too small: {steps} steps < {round_to}")
    return steps



def cost_usd(billed_s: float, price_per_hour: float = PRICE_PER_HOUR_USD) -> float:
    """On-demand price of billed_s seconds, rounded to cents. (Spot is cheaper; this is the
    upper bound you plan with.)"""
    hours = billed_s / 3600
    return round(hours * price_per_hour, 2)



# --------------------------------------------------------------------------- #
# TODO (you): the SageMaker job request
# --------------------------------------------------------------------------- #


def training_job_request(cfg: JobConfig) -> dict:
    """The keyword arguments for boto3's sagemaker.create_training_job(**request).

    Required content (the tests check each item):
    - TrainingJobName = cfg.job_name; RoleArn = cfg.role_arn
    - AlgorithmSpecification:
        TrainingImage = cfg.image_uri, TrainingInputMode = "File",
        ContainerEntrypoint = ["bash", f"{CONTAINER_CODE_DIR}/cloud/sm_train.sh"],
        MetricDefinitions = METRIC_DEFINITIONS
    - InputDataConfig: ONE channel named "code", S3Prefix cfg.code_s3_uri,
        S3DataDistributionType "FullyReplicated"
    - OutputDataConfig: S3OutputPath = f"s3://{cfg.bucket}/output"
    - ResourceConfig: InstanceType, InstanceCount 1, VolumeSizeInGB
    - CheckpointConfig: S3Uri = f"s3://{cfg.bucket}/checkpoints/{cfg.job_name}",
        LocalPath = CONTAINER_CHECKPOINT_DIR
    - Environment = cfg.env, every value a str (SageMaker rejects ints)
    - EnableManagedSpotTraining = cfg.use_spot
    - StoppingCondition: MaxRuntimeInSeconds = cfg.max_run_s, and ONLY when spot is used,
        MaxWaitTimeInSeconds = cfg.max_run_s + cfg.spot_wait_s
    - Tags = [{"Key": k, "Value": v} for each item of cfg.tags]

    Raise ValueError if the job name is invalid (empty, > 63 chars, any character other than
    letters, digits and hyphens, or not starting AND ending with a letter or digit).

    Hints:
    - Valid name pattern: r"[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}" with re.fullmatch.
    - AWS rule: MaxWaitTimeInSeconds must be >= MaxRuntimeInSeconds, and must NOT be set
      without spot. That is why spot_wait_s is added, not used alone.
    - The tests validate your dict against the real SageMaker API schema (botocore),
      offline. A typo in a key name fails there before it costs a launch.
    """
    if not re.fullmatch(r"[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}", cfg.job_name):
        raise ValueError(f"invalid SageMaker job name: {cfg.job_name!r}")

    stopping = {"MaxRuntimeInSeconds": cfg.max_run_s}
    if cfg.use_spot:
        # AWS: wait time must be >= run time, and is only allowed with spot
        stopping["MaxWaitTimeInSeconds"] = cfg.max_run_s + cfg.spot_wait_s

    return {
        "TrainingJobName": cfg.job_name,
        "RoleArn": cfg.role_arn,
        "AlgorithmSpecification": {
            "TrainingImage": cfg.image_uri,
            "TrainingInputMode": "File",
            "ContainerEntrypoint": ["bash", f"{CONTAINER_CODE_DIR}/cloud/sm_train.sh"],
            "MetricDefinitions": METRIC_DEFINITIONS,
        },
        "InputDataConfig": [
            {
                "ChannelName": "code",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": cfg.code_s3_uri,
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
            }
        ],
        "OutputDataConfig": {"S3OutputPath": f"s3://{cfg.bucket}/output"},
        "ResourceConfig": {
            "InstanceType": cfg.instance_type,
            "InstanceCount": 1,
            "VolumeSizeInGB": cfg.volume_gb,
        },
        "CheckpointConfig": {
            "S3Uri": f"s3://{cfg.bucket}/checkpoints/{cfg.job_name}",
            "LocalPath": CONTAINER_CHECKPOINT_DIR,
        },
        "Environment": {k: str(v) for k, v in cfg.env.items()},
        "EnableManagedSpotTraining": bool(cfg.use_spot),
        "StoppingCondition": stopping,
        "Tags": [{"Key": k, "Value": v} for k, v in cfg.tags.items()],
    }



# --------------------------------------------------------------------------- #
# TODO (you): resume after a spot interruption (runs inside the container)
# --------------------------------------------------------------------------- #


def latest_checkpoint(checkpoints_dir: str | Path) -> Path | None:
    """The newest COMPLETE checkpoint folder in checkpoints_dir, or None.

    A folder counts if:
    - its name is all digits ("000015", "002000"), so "last" and stray files are ignored;
    - it contains pretrained_model/train_config.json AND training_state/training_step.json.
      A spot interruption can hit in the middle of saving: then a folder exists with only
      half of its files, and resuming from it crashes the restarted job.
    "Newest" = largest step number (int of the folder name), not the newest file time.

    Return None if the directory does not exist or has no complete checkpoint.
    """
    root = Path(checkpoints_dir)              # works for str or Path
    if not root.is_dir():
        return None

    best, best_step = None, -1
    for folder in root.iterdir():
        if not (folder.is_dir() and folder.name.isdigit()):
            continue                          # skips "last", "notes.txt", "0abc"
        complete = (
            (folder / "pretrained_model" / "train_config.json").is_file()
            and (folder / "training_state" / "training_step.json").is_file()
        )
        if not complete:
            continue                          # half-saved: a spot interruption hit mid-save
        step = int(folder.name)
        if step > best_step:
            best, best_step = folder, step
    return best



# --------------------------------------------------------------------------- #
# Plumbing: CLI used by cloud/sm_train.sh inside the container
# --------------------------------------------------------------------------- #


def _main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "latest-checkpoint":
        ckpt = latest_checkpoint(argv[1])
        if ckpt is not None:
            print(ckpt)
        return 0
    print("usage: python -m bimanual_il.cloud latest-checkpoint <checkpoints_dir>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))

