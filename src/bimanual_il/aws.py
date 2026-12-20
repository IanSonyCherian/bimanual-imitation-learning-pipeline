"""AWS plumbing for Task 3 (boto3). You do not need to change this file.

Credentials come from `aws login` (AWS CLI >= 2.32). boto3 picks them up automatically
for the profile in AWS_PROFILE (or the default profile).
"""

import time
from pathlib import Path

from bimanual_il.cloud import REGION


def _session(profile: str | None = None):
    import boto3

    return boto3.Session(profile_name=profile, region_name=REGION)


def whoami(profile: str | None = None) -> str:
    """ARN of the identity the credentials belong to (proves the login works)."""
    return _session(profile).client("sts").get_caller_identity()["Arn"]


def role_arn(role_name: str, profile: str | None = None) -> str:
    """Full ARN of an IAM role, whatever its path (/ or /service-role/)."""
    return _session(profile).client("iam").get_role(RoleName=role_name)["Role"]["Arn"]


def upload_code(repo_root: Path, bucket: str, prefix: str, profile: str | None = None) -> str:
    """Upload what the container needs: cloud/sm_train.sh and src/bimanual_il/*.py.
    Returns the S3 prefix URI for the "code" channel."""
    s3 = _session(profile).client("s3")
    files = [repo_root / "cloud" / "sm_train.sh", *sorted((repo_root / "src" / "bimanual_il").glob("*.py"))]
    for f in files:
        key = f"{prefix.rstrip('/')}/{f.relative_to(repo_root).as_posix()}"
        s3.upload_file(str(f), bucket, key)
    return f"s3://{bucket}/{prefix.rstrip('/')}/"


def create_training_job(request: dict, profile: str | None = None) -> str:
    resp = _session(profile).client("sagemaker").create_training_job(**request)
    return resp["TrainingJobArn"]


def describe(job_name: str, profile: str | None = None) -> dict:
    return _session(profile).client("sagemaker").describe_training_job(TrainingJobName=job_name)


def log_events(job_name: str, profile: str | None = None) -> list[tuple[float, str]]:
    """All CloudWatch log events of a training job as (unix_time_s, message), oldest first.
    Log group /aws/sagemaker/TrainingJobs, one stream per instance (job_name/algo-1-...)."""
    logs = _session(profile).client("logs")
    group = "/aws/sagemaker/TrainingJobs"
    streams = logs.describe_log_streams(logGroupName=group, logStreamNamePrefix=f"{job_name}/")
    events: list[tuple[float, str]] = []
    for s in streams.get("logStreams", []):
        kwargs = {"logGroupName": group, "logStreamName": s["logStreamName"], "startFromHead": True}
        token = None
        while True:
            page = logs.get_log_events(**kwargs, **({"nextToken": token} if token else {}))
            events += [(e["timestamp"] / 1000.0, e["message"]) for e in page["events"]]
            if page["nextForwardToken"] == token:
                break
            token = page["nextForwardToken"]
    return sorted(events)


def wait_until_done(job_name: str, profile: str | None = None, poll_s: int = 60) -> dict:
    """Block until the job has finished (Completed / Failed / Stopped), printing status changes."""
    last = None
    while True:
        d = describe(job_name, profile)
        state = (d["TrainingJobStatus"], d.get("SecondaryStatus"))
        if state != last:
            print(time.strftime("%H:%M:%S"), *state, flush=True)
            last = state
        if d["TrainingJobStatus"] in ("Completed", "Failed", "Stopped"):
            return d
        time.sleep(poll_s)


def download_model(job_name: str, dest: Path, profile: str | None = None) -> Path:
    """Download the job's model.tar.gz (the final policy) to dest/ and return the file path."""
    d = describe(job_name, profile)
    uri = d["ModelArtifacts"]["S3ModelArtifacts"]
    bucket, key = uri.removeprefix("s3://").split("/", 1)
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "model.tar.gz"
    _session(profile).client("s3").download_file(bucket, key, str(out))
    return out
