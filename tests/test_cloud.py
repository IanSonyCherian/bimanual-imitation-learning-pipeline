"""Cloud training (SageMaker) tests. Run from the repo root: pytest tests/test_cloud.py -v"""

import subprocess
import sys
from pathlib import Path

import pytest

from bimanual_il import cloud as c

ROOT = Path(__file__).resolve().parents[1]

# Real lerobot-train 0.7.1 output (CPU run), plus noise as it appears in CloudWatch.
LOG = """\
[bil] 19:46:58 start: Python 3.12.13
WARNING 2026-12-19 19:48:36 ts/utils.py:276 Unknown fields in DatasetInfo: ['files_size_in_mb'].
INFO 2026-12-19 19:48:37 ot_train.py:792 num_learnable_params=51613582 (52M)
Training:  33%|███▎      | 10/30 [01:03<01:49,  5.46s/step]INFO 2026-12-19 19:49:41 ot_train.py:887 step:10 smpl:80 ep:0 epch:0.07 loss:39.594 grdn:585.342 lr:1.0e-05 data_s:0.612 prep_s:0.039 updt_s:5.672 step_s:6.324 smp/s:1 l1_loss:0.886 kld_loss:3.871
INFO 2026-12-19 19:50:08 ot_train.py:929 Checkpoint policy after step 15
INFO 2026-12-19 19:50:35 ot_train.py:887 step:20 smpl:160 ep:0 epch:0.13 loss:12.614 grdn:265.722 lr:1.0e-05 data_s:0.005 prep_s:0.028 updt_s:5.416 step_s:5.450 smp/s:1 l1_loss:0.805 kld_loss:1.181
INFO 2026-12-19 19:51:28 ot_train.py:887 step:30 smpl:240 ep:1 epch:0.20 loss:8.691 grdn:194.233 lr:1.0e-05 data_s:0.003 prep_s:0.026 updt_s:5.266 step_s:5.298 smp/s:2 l1_loss:0.725 kld_loss:0.797
INFO 2026-12-20 01:02:03 ot_train.py:887 step:12K smpl:96K ep:240 epch:6.00 loss:0.412 grdn:21.300 lr:1.0e-05 data_s:0.004 prep_s:0.026 updt_s:0.162 step_s:0.170 smp/s:47 l1_loss:0.090 kld_loss:0.032
INFO 2026-12-20 01:02:04 ot_train.py:887 step:12K l1_loss:0.090 kld_loss:0.032
[bil] 01:30:00 done
""".splitlines()


# --- parse_big_number --------------------------------------------------------------


@pytest.mark.parametrize("text, value", [("950", 950.0), ("0", 0.0), ("12K", 12_000.0),
                                         ("1.5M", 1_500_000.0), ("2B", 2e9), ("0.07", 0.07)])
def test_parse_big_number(text, value):
    assert c.parse_big_number(text) == pytest.approx(value)


@pytest.mark.parametrize("text", ["", "abc", "12X", "K"])
def test_parse_big_number_rejects(text):
    with pytest.raises(ValueError):
        c.parse_big_number(text)


# --- parse_train_log -----------------------------------------------------------------


def test_parse_log_finds_exactly_the_training_lines():
    recs = c.parse_train_log(LOG)
    assert [r["step"] for r in recs] == [10, 20, 30, 12_000]


def test_parse_log_values_and_keys():
    first, *_, last = c.parse_train_log(LOG)
    assert set(first) == {"step", "loss", "lr", "data_s", "updt_s", "step_s"}
    assert first["loss"] == pytest.approx(39.594)  # not l1_loss (0.886) or kld_loss (3.871)
    assert first["step_s"] == pytest.approx(6.324)
    assert first["lr"] == pytest.approx(1e-5)
    assert last["loss"] == pytest.approx(0.412)
    assert all(type(v) is float for v in first.values())


def test_parse_log_accepts_any_iterable():
    assert len(c.parse_train_log(iter(LOG))) == 4


def test_parse_log_missing_field_is_an_error():
    with pytest.raises(KeyError):
        c.parse_train_log(["INFO step:5 loss:1.0 lr:1e-5 data_s:0.1 updt_s:0.2"])  # no step_s


# --- seconds_per_step ------------------------------------------------------------------


def test_seconds_per_step_skips_warmup_and_uses_median():
    recs = [{"step_s": s} for s in (15.0, 0.20, 0.21, 0.19, 9.0, 0.20)]
    assert c.seconds_per_step(recs) == pytest.approx(0.20)


def test_seconds_per_step_on_real_log():
    # records after skipping the first: step_s 5.450, 5.298, 0.170 -> median 5.298
    assert c.seconds_per_step(c.parse_train_log(LOG)) == pytest.approx(5.298)


def test_seconds_per_step_skip_parameter():
    recs = [{"step_s": s} for s in (15.0, 1.0)]
    assert c.seconds_per_step(recs, skip_first=0) == pytest.approx(8.0)


def test_seconds_per_step_needs_records():
    with pytest.raises(ValueError):
        c.seconds_per_step([{"step_s": 15.0}])


# --- steps_for_budget / cost -------------------------------------------------------------


def test_steps_for_budget_known_value():
    # (4500 - 300) * 0.9 / 0.2 = 18900 -> rounded down to 18000
    assert c.steps_for_budget(4500, 0.2, 300) == 18_000


def test_steps_for_budget_rounding_and_type():
    steps = c.steps_for_budget(3600, 0.15, 240, safety=1.0, round_to=500)
    assert steps == 22_000 and type(steps) is int


@pytest.mark.parametrize("args", [(4500, 0.0, 300), (4500, -1.0, 300), (300, 0.2, 300),
                                  (500, 0.2, 300), (4500, 0.2, 300, 0.0), (4500, 0.2, 300, 1.5)])
def test_steps_for_budget_rejects(args):
    with pytest.raises(ValueError):
        c.steps_for_budget(*args)


def test_cost():
    assert c.cost_usd(3600) == pytest.approx(1.49)
    assert c.cost_usd(4500) == pytest.approx(1.87)
    assert c.cost_usd(1800, price_per_hour=2.0) == pytest.approx(1.0)


# --- training_job_request ------------------------------------------------------------------


def _cfg(**kw) -> c.JobConfig:
    base = {
        "job_name": "act-25demos-20261220-101500",
        "role_arn": "arn:aws:iam::123456789012:role/SageMakerExecutionRole-bimanual",
        "bucket": "sagemaker-bimanual-123456789012",
        "code_s3_uri": "s3://sagemaker-bimanual-123456789012/code/act-25demos-20261220-101500/",
        "env": {"STEPS": "18000", "EPISODES": "[1,2,3]"},
        "max_run_s": 4500,
        "tags": {"project": "bimanual-il"},
    }
    base.update(kw)
    return c.JobConfig(**base)


def test_request_core_fields():
    r = c.training_job_request(_cfg())
    assert r["TrainingJobName"] == "act-25demos-20261220-101500"
    assert r["RoleArn"].endswith("SageMakerExecutionRole-bimanual")
    alg = r["AlgorithmSpecification"]
    assert alg["TrainingImage"] == c.TRAINING_IMAGE and alg["TrainingInputMode"] == "File"
    assert alg["ContainerEntrypoint"] == ["bash", "/opt/ml/input/data/code/cloud/sm_train.sh"]
    assert alg["MetricDefinitions"] == c.METRIC_DEFINITIONS
    assert r["ResourceConfig"]["InstanceType"] == "ml.g5.xlarge"
    assert r["ResourceConfig"]["InstanceCount"] == 1
    assert r["OutputDataConfig"]["S3OutputPath"] == "s3://sagemaker-bimanual-123456789012/output"
    assert r["Tags"] == [{"Key": "project", "Value": "bimanual-il"}]


def test_request_code_channel():
    (ch,) = c.training_job_request(_cfg())["InputDataConfig"]
    assert ch["ChannelName"] == "code"
    s3 = ch["DataSource"]["S3DataSource"]
    assert s3["S3Uri"].endswith("/code/act-25demos-20261220-101500/")
    assert s3["S3DataType"] == "S3Prefix" and s3["S3DataDistributionType"] == "FullyReplicated"


def test_request_spot_and_checkpoints():
    r = c.training_job_request(_cfg())
    assert r["EnableManagedSpotTraining"] is True
    assert r["StoppingCondition"] == {"MaxRuntimeInSeconds": 4500, "MaxWaitTimeInSeconds": 8100}
    assert r["CheckpointConfig"] == {
        "S3Uri": "s3://sagemaker-bimanual-123456789012/checkpoints/act-25demos-20261220-101500",
        "LocalPath": "/opt/ml/checkpoints",
    }


def test_request_on_demand_has_no_wait_time():
    r = c.training_job_request(_cfg(use_spot=False))
    assert r["EnableManagedSpotTraining"] is False
    assert r["StoppingCondition"] == {"MaxRuntimeInSeconds": 4500}


def test_request_env_values_are_strings():
    r = c.training_job_request(_cfg(env={"STEPS": 18000, "SEED": 0}))
    assert r["Environment"] == {"STEPS": "18000", "SEED": "0"}


@pytest.mark.parametrize("name", ["", "-act", "act_25", "act 25", "a" * 64, "act--ok-but-ends-"])
def test_request_rejects_bad_names(name):
    with pytest.raises(ValueError):
        c.training_job_request(_cfg(job_name=name))


@pytest.mark.parametrize("use_spot", [True, False])
def test_request_matches_real_sagemaker_schema(use_spot):
    """Offline check against the SageMaker API definition shipped with botocore."""
    botocore_validate = pytest.importorskip("botocore.validate")
    import botocore.session

    shape = (botocore.session.get_session().get_service_model("sagemaker")
             .operation_model("CreateTrainingJob").input_shape)
    report = botocore_validate.ParamValidator().validate(c.training_job_request(_cfg(use_spot=use_spot)), shape)
    assert not report.has_errors(), report.generate_report()


# --- latest_checkpoint -----------------------------------------------------------------------


def _ckpt(root: Path, name: str, complete: bool = True) -> Path:
    d = root / name
    (d / "pretrained_model").mkdir(parents=True)
    (d / "pretrained_model" / "train_config.json").write_text("{}")
    if complete:
        (d / "training_state").mkdir()
        (d / "training_state" / "training_step.json").write_text('{"step": 1}')
    return d


def test_latest_checkpoint_picks_newest_complete(tmp_path):
    _ckpt(tmp_path, "000015")
    best = _ckpt(tmp_path, "002000")
    _ckpt(tmp_path, "003000", complete=False)  # interrupted while saving
    (tmp_path / "last").symlink_to("003000")
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "0abc").mkdir()
    assert c.latest_checkpoint(tmp_path) == best


def test_latest_checkpoint_numeric_not_alphabetic(tmp_path):
    _ckpt(tmp_path, "9000")
    best = _ckpt(tmp_path, "10000")
    assert c.latest_checkpoint(str(tmp_path)) == best  # str input works too


def test_latest_checkpoint_none_cases(tmp_path):
    assert c.latest_checkpoint(tmp_path / "missing") is None
    assert c.latest_checkpoint(tmp_path) is None
    _ckpt(tmp_path, "000500", complete=False)
    assert c.latest_checkpoint(tmp_path) is None


def test_latest_checkpoint_cli(tmp_path):
    best = _ckpt(tmp_path, "000100")
    out = subprocess.run([sys.executable, "-m", "bimanual_il.cloud", "latest-checkpoint", str(tmp_path)],
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == str(best)


# --- sanity checks -----------------------------------------------------------------------------


def test_container_script_is_valid_bash():
    subprocess.run(["bash", "-n", str(ROOT / "cloud" / "sm_train.sh")], check=True)
