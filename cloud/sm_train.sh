#!/usr/bin/env bash
# Start script of the SageMaker training job. Runs INSIDE the AWS PyTorch container
# (plumbing; you do not need to change it). SageMaker starts it via ContainerEntrypoint.
#
# Parameters arrive as environment variables (JobConfig.env):
#   DATASET_REPO_ID, EPISODES ("[0,1,...]"), STEPS, BATCH_SIZE, SAVE_FREQ, LOG_FREQ, SEED,
#   SAVE_CHECKPOINT (true/false), JOB_TAG, DEVICE (cuda/cpu), NUM_WORKERS
#
# Spot: SageMaker syncs /opt/ml/checkpoints to S3 while the job runs and restores it when an
# interrupted job restarts. This script then resumes from the newest COMPLETE checkpoint.
set -euo pipefail

CODE_DIR="${BIL_CODE_DIR:-/opt/ml/input/data/code}"
CKPT_ROOT="${BIL_CKPT_DIR:-/opt/ml/checkpoints}"
MODEL_DIR="${BIL_MODEL_DIR:-/opt/ml/model}"
VENV="${BIL_VENV:-/opt/bil-venv}"
DEVICE="${DEVICE:-cuda}"
RUN_DIR="$CKPT_ROOT/run"
log() { echo "[bil] $(date -u +%H:%M:%S) $*"; }

log "start: $(python3 --version 2>&1)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || log "no nvidia-smi"

if [ "${BIL_SKIP_INSTALL:-0}" != "1" ]; then
  log "installing uv and lerobot[aloha,training]==0.7.1 (same versions as the laptop)"
  python3 -m pip install --quiet --disable-pip-version-check uv
  python3 -m uv venv --quiet --python 3.12 "$VENV"
  # auto: uv picks the PyTorch CUDA build that matches the GPU driver it finds.
  UV_TORCH_BACKEND=auto python3 -m uv pip install --quiet --python "$VENV/bin/python" \
    "lerobot[aloha,training]==0.7.1"
  PY="$VENV/bin/python"
  TRAIN="$VENV/bin/lerobot-train"
else
  PY="$(command -v python)"
  TRAIN="$(command -v lerobot-train)"
fi
# The AWS image puts its own CUDA 13.0 / cuDNN libraries on LD_LIBRARY_PATH, and on Linux that
# variable wins over the library paths built into PyTorch's pip packages. cuDNN 9.26 (pip) then
# loaded mismatched parts from the image and failed at the first convolution
# (CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED, probe of 2026-12-20). Fix: the venv's NVIDIA libraries
# go first; the image's folders stay behind them so the GPU driver is still found.
log "LD_LIBRARY_PATH of the image: ${LD_LIBRARY_PATH:-<empty>}"
PIP_NV_LIBS="$("$PY" -c 'import glob, os, site; print(":".join(sorted(d for p in site.getsitepackages() for d in glob.glob(os.path.join(p, "nvidia", "*", "lib")))))')"
export LD_LIBRARY_PATH="${PIP_NV_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
log "LD_LIBRARY_PATH for training: ${LD_LIBRARY_PATH:-<empty>}"

log "env ready: $("$PY" -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.is_available())')"
if [ "$DEVICE" = "cuda" ]; then
  "$PY" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else "CUDA not available: stopping before the GPU budget is wasted on nothing")'
  # Pre-flight: forward + backward of the exact camera network ACT trains (ResNet18, batch 8,
  # 480x640). Fails in seconds if cuDNN is broken, instead of deep inside lerobot-train.
  "$PY" - <<'PYEOF'
import sys
import torch
import torchvision

try:
    net = torchvision.models.resnet18(weights=None).cuda()
    x = torch.randn(8, 3, 480, 640, device="cuda")
    net(x).sum().backward()
    torch.cuda.synchronize()
except Exception as e:  # noqa: BLE001
    sys.exit(f"[bil] PRE-FLIGHT FAILED (cuDNN/GPU): {type(e).__name__}: {e}")
print(f"[bil] pre-flight OK: cuDNN {torch.backends.cudnn.version()}, ResNet18 forward+backward on "
      f"{torch.cuda.get_device_name(0)}", flush=True)
PYEOF
fi

export PYTHONPATH="$CODE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
CKPT="$("$PY" -m bimanual_il.cloud latest-checkpoint "$RUN_DIR/checkpoints")"
COMMON=(--steps="$STEPS" --save_freq="$SAVE_FREQ" --log_freq="$LOG_FREQ" --dataset.video_backend=pyav)

if [ -n "$CKPT" ]; then
  log "resuming from $CKPT"
  "$TRAIN" --config_path="$CKPT/pretrained_model/train_config.json" --resume=true "${COMMON[@]}"
else
  log "fresh run"
  rm -rf "$RUN_DIR"  # lerobot refuses an existing output_dir unless resuming
  "$TRAIN" --policy.type=act --policy.device="$DEVICE" --policy.push_to_hub=false \
    --dataset.repo_id="$DATASET_REPO_ID" --dataset.episodes="$EPISODES" \
    --env.type=aloha --env.task=AlohaTransferCube-v0 --env_eval_freq=0 \
    --batch_size="$BATCH_SIZE" --seed="$SEED" --num_workers="${NUM_WORKERS:-3}" \
    --save_checkpoint="${SAVE_CHECKPOINT:-true}" --trackio.enable=false \
    --output_dir="$RUN_DIR" --job_name="${JOB_TAG:-act}" "${COMMON[@]}"
fi

FINAL="$("$PY" -m bimanual_il.cloud latest-checkpoint "$RUN_DIR/checkpoints")"
if [ -n "$FINAL" ]; then
  mkdir -p "$MODEL_DIR"
  cp -r "$FINAL/pretrained_model" "$MODEL_DIR/"
  basename "$FINAL" > "$MODEL_DIR/checkpoint_step.txt"
  log "final policy from $FINAL copied to $MODEL_DIR (SageMaker uploads it as model.tar.gz)"
fi
log "done"
