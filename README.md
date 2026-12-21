# bimanual-imitation-learning-pipeline

[![CI](https://github.com/IanSonyCherian/bimanual-imitation-learning-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/IanSonyCherian/bimanual-imitation-learning-pipeline/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![ACT success: 82%](https://img.shields.io/badge/ACT_success-82%25_%2841%2F50%29-brightgreen)](#results)

[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LeRobot 0.7.1](https://img.shields.io/badge/LeRobot-0.7.1-FFD21E?logo=huggingface&logoColor=black)](https://github.com/huggingface/lerobot)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-ALOHA_sim-0B3D91)](https://mujoco.org/)
[![AWS SageMaker](https://img.shields.io/badge/AWS-SageMaker-FF9900)](https://aws.amazon.com/sagemaker/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

![ACT-50 transferring the cube in simulation](docs/robot.gif)

I built an end-to-end pipeline that teaches a simulated two-arm ALOHA robot to pick up a cube and pass it from one arm to the other. The robot learns from 50 human teleoperation demos (imitation learning). I built the data checks, policies on PyTorch, the cloud training setup on AWS SageMaker, a FastAPI inference service, a 50 Hz robot control loop with a safety fallback, and the validation metrics. The best model, ACT, succeeds in 82% of 50 test episodes.

## Results

All policies were evaluated on the same 50 cube positions (seeds 1000-1049), through the
deployed inference service, in simulation (MuJoCo, `AlohaTransferCube-v0`).

| Policy | Made by | Demos | Success | 95% CI (Wilson) |
| --- | --- | --- | --- | --- |
| ACT-50 | LeRobot ACT, trained by me on SageMaker | 50 | 41/50 = **82%** | 69-90% |
| ACT-25 | LeRobot ACT, trained by me on SageMaker | 25 | 23/50 = 46% | 33-60% |
| MLP | written and trained by me | 45 | 0/50 = 0% | 0-7% |
| CNN | written and trained by me | 45 | 0/50 = 0% | 0-7% |

| Metric | Value |
| --- | --- |
| Data efficiency (ACT, 25 -> 50 demos) | 46% -> 82%, intervals do not overlap |
| Time-to-validated-skill (lower CI bound >= 30%) | ACT-25 after 16.4 h wall clock, 1.2 h compute |
| Cloud cost (2 training jobs + probes, ml.g5.xlarge on-demand) | about $3.80 |

Going from 25 to 50 demos raised ACT's success from 46% to 82%. My own MLP and CNN both scored 0/50. They predict one action at a time from the current observation, and in my training data the action is almost the same as the current joint position, so a low loss does not require learning the task: my models beat the copy-the-input baseline (val MSE 0.021 vs 0.105) and still never completed it. ACT predicts a chunk of 100 future actions, which gives it a plan instead of a single guess.

### Latency and the safety fallback

![Success and smoothness vs latency](docs/fallback_vs_latency.png)

When the service answers late, I would ship the "chunk" fallback: keep executing the rest of the previous action chunk instead of freezing. It scored equal or higher at every latency (84% vs 68% at 100 ms), but with 50 episodes per cell the intervals overlap, so this is a trend and not a proven win. On a real arm I would add a per-tick jump limit and a maximum chunk age before trusting it.

Full design decision: [docs/fallback_decision.md](docs/fallback_decision.md)

### Inference service (CPU laptop)

| Policy | Server inference p50 | Round trip p50 / p99 | Over 20 ms budget |
| --- | --- | --- | --- |
| MLP | 2.3 ms | 9.6 / 16.4 ms | 0% |
| CNN | 3.2 ms | 11.2 / 21.7 ms | 1.7% |
| ACT | 334 ms | 346 / 415 ms | 100% (returns 100 actions = 2 s of motion) |

## How it works

```
50 human demos (LeRobot dataset)
  -> data quality check  -> episode split + 25/50 subsets 
  -> training: ACT on AWS SageMaker | own MLP/CNN in PyTorch 
  -> FastAPI inference service 
  -> 50 Hz robot client with timeout + fallback, MuJoCo simulator 
  -> metrics: success rate + Wilson CI, time-to-validated-skill, data efficiency 
  -> design decision: fallback under latency 
```

| Part | Written by me | Used |
| --- | --- | --- |
| Data quality checks | `src/bimanual_il/data_quality.py` | LeRobot dataset loader |
| Split and subsets | `src/bimanual_il/splits.py` | |
| Cloud training | `src/bimanual_il/cloud.py` (log parsing, step budget, cost, job request) | LeRobot ACT + `lerobot-train`, AWS SageMaker |
| Own policies | `src/bimanual_il/policy.py` (normalizer, MLP, CNN, training loop, early stopping) | PyTorch |
| Inference service | `src/bimanual_il/inference.py` (validation, PyTorch inference, latency tracking) | FastAPI, LeRobot ACT runner |
| Robot client | `src/bimanual_il/client.py` (controller, fallback, 50 Hz loop) | gym-aloha / MuJoCo |
| Metrics | `src/bimanual_il/metrics.py`, `src/bimanual_il/latency_study.py` | |
| Design decision | `docs/fallback_decision.md` | |

## Run it

```
uv venv --python 3.12 && source .venv/bin/activate
make install
make test        # 229 tests
make pipeline    # data check -> splits -> own policies -> ACT -> deployment check -> evaluation -> report
make all         # + latency study + robot video
```

`make pipeline` uses the ACT models in `models/`. `TRAIN_ACT=1 make pipeline` launches new
SageMaker training jobs instead (AWS account, `configs/aws.json`, see `configs/aws.example.json`).

## Limitations and next steps

- **More evidence before decisions.** Each model was trained once and evaluated on 50 episodes. Several training seeds and more episodes would show how much of the 25 -> 50 demo gain is real.
- **Safety on a real arm.** The fallback study ran in simulation. On hardware I would add a limit on the joint jump per control step and a maximum age for an action chunk.
- **Own policies.** My MLP and CNN reached 0% success. Next: predict action chunks instead of single actions, and compare offline loss with task success early, because the two disagreed here.

## Credits

- ALOHA and ACT: Zhao, Kumar, Levine, Finn, [*Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*](https://arxiv.org/abs/2304.13705), RSS 2023
- [LeRobot](https://github.com/huggingface/lerobot) (ACT implementation, dataset format, `lerobot/aloha_sim_transfer_cube_human`)
- [gym-aloha](https://github.com/huggingface/gym-aloha) (MuJoCo simulation)
