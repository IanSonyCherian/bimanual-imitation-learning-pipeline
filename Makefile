# One command for the whole chain:  make pipeline
#   data check -> splits -> own policies -> ACT (cloud, opt-in) -> deployment check -> evaluation -> report
# Run from the repo root. Each step is also its own target (make data, make eval, ...).

PY ?= python
ACT25 ?= models/act-25demos-20261220-105625/pretrained_model
ACT50 ?= models/act-50demos-20261220-132356/pretrained_model
# TRAIN_ACT=1 launches NEW SageMaker training jobs (about $1.80 each); 0 uses the existing models
TRAIN_ACT ?= 0
VIDEO_SEED ?= 1001

.PHONY: help install test lint data own act deploy-check eval report latency video pipeline all

help:
	@echo "make pipeline   data check -> splits -> own policies -> ACT -> deployment check -> eval -> report"
	@echo "make all        pipeline + latency study + robot video"
	@echo "make test       all tests      make lint   ruff"
	@echo "TRAIN_ACT=1     also launch new ACT training on SageMaker (otherwise the existing models are used)"

install:
	uv pip install -e ".[lerobot,aws,serve,report,dev]"

test:
	$(PY) -m pytest tests -q

lint:
	ruff check .

data:                                   # data quality check + split
	$(PY) scripts/check_data.py
	$(PY) scripts/make_splits.py

own:                                    # own MLP / CNN policies
	$(PY) scripts/train_policy.py --model mlp
	$(PY) scripts/train_policy.py --model cnn

act:                                    # ACT on SageMaker
ifeq ($(TRAIN_ACT),1)
	$(PY) scripts/act_cloud.py check
	$(PY) scripts/act_cloud.py train --demos 25 --on-demand
	$(PY) scripts/act_cloud.py wait
	$(PY) scripts/act_cloud.py download
	$(PY) scripts/act_cloud.py train --demos 50 --on-demand
	$(PY) scripts/act_cloud.py wait
	$(PY) scripts/act_cloud.py download
	@echo "New models are in models/. Set ACT25=... ACT50=... to evaluate them."
else
	@test -d $(ACT25) && test -d $(ACT50) || (echo "ACT models missing: run with TRAIN_ACT=1 or set ACT25/ACT50"; exit 1)
	@echo "Using existing ACT models: $(ACT25) $(ACT50)"
endif

deploy-check:                           # inference service answers, parity with offline
	$(PY) scripts/bench_service.py --policy own_cnn --requests 100
	$(PY) scripts/bench_service.py --policy act --path $(ACT50) --requests 20

eval:                                   # 50 episodes each through the service
	$(PY) scripts/evaluate.py --name act25 --policy act --path $(ACT25)
	$(PY) scripts/evaluate.py --name act50 --policy act --path $(ACT50)
	$(PY) scripts/evaluate.py --name own_mlp --policy own_mlp
	$(PY) scripts/evaluate.py --name own_cnn --policy own_cnn

report:
	$(PY) scripts/metrics_report.py

latency:                                # fallback under latency
	$(PY) scripts/latency_study.py --path $(ACT50)
	cp reports/latency/fallback_vs_latency.png docs/

video:
	$(PY) scripts/record_episode.py --policy act --path $(ACT50) --seed $(VIDEO_SEED) --gif
	cp reports/videos/act_seed$(VIDEO_SEED).gif docs/robot.gif

pipeline: test data own act deploy-check eval report

all: pipeline latency video
