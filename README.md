# bimanual-imitation-learning-pipeline

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LeRobot 0.7.1](https://img.shields.io/badge/LeRobot-0.7.1-FFD21E?logo=huggingface&logoColor=black)](https://github.com/huggingface/lerobot)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-ALOHA_sim-0B3D91)](https://mujoco.org/)
[![AWS SageMaker](https://img.shields.io/badge/AWS-SageMaker-FF9900)](https://aws.amazon.com/sagemaker/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

![ACT-50 transferring the cube in simulation](docs/robot.gif)

I built an end-to-end pipeline that teaches a simulated two-arm ALOHA robot to pick up a cube and pass it from one arm to the other. The robot learns from 50 human teleoperation demos (imitation learning). I built the data checks, policies on PyTorch, the cloud training setup on AWS SageMaker, a FastAPI inference service, a 50 Hz robot control loop with a safety fallback, and the validation metrics. The best model, ACT, succeeds in 82% of 50 test episodes.

## Results

Both ACT models were tested on the same 50 starting positions of the cube in a physics simulator (MuJoCo).

| Policy | Made by | Demos | Success | 95% CI (Wilson) |
| --- | --- | --- | --- | --- |
| ACT-50 | LeRobot ACT, trained by me on SageMaker | 50 | 41/50 = **82%** | 69-90% |
| ACT-25 | LeRobot ACT, trained by me on SageMaker | 25 | 23/50 = 46% | 33-60% |

**95% CI (Wilson):** 50 tests cannot give the exact success rate; another 50 tests would give a slightly different number. The 95% confidence interval (CI) is the range that contains the true success rate with 95% confidence. It is computed with the Wilson score interval, a standard method for success rates measured over a limited number of trials. Unlike the simple "rate ± 1.96 × standard error" rule, it stays meaningful for small test counts and for rates near 0% or 100%.

<details>
<summary>How it is calculated</summary>

For k successes in n trials, p = k / n and z = 1.96 (95%):

- center = (p + z² / 2n) / (1 + z² / n)
- half-width = z · √( p(1 − p) / n + z² / 4n² ) / (1 + z² / n)
- interval = center ± half-width

Example, ACT-50: k = 41, n = 50, p = 0.82 → 69% to 90%. Implemented in `src/bimanual_il/metrics.py`.
</details>

| Metric | Value |
| --- | --- |
| Data efficiency (ACT, 25 -> 50 demos) | 46% -> 82%, intervals do not overlap |
| Time-to-validated-skill (lower CI bound >= 30%) | ACT-25 after 16.4 h wall clock, 1.2 h compute |
| Cloud cost (2 training jobs + probes, ml.g5.xlarge on-demand) | about $3.80 |

With 25 demos the robot succeeded in 46% of the tests; with 50 demos, in 82%. So more demos made it much better.

### Latency and the safety fallback

![Success and smoothness vs latency](docs/fallback_vs_latency.png)

When the service answers late, I would ship the "chunk" fallback: keep executing the rest of the previous action chunk instead of freezing. It scored equal or higher at every latency (84% vs 68% at 100 ms), but with 50 episodes per cell the intervals overlap, so this is a trend and not a proven win. On a real arm I would add a per-tick jump limit and a maximum chunk age before trusting it.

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

## Credits

- ALOHA and ACT: Zhao, Kumar, Levine, Finn, [*Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*](https://arxiv.org/abs/2304.13705), RSS 2023
- [LeRobot](https://github.com/huggingface/lerobot) (ACT implementation, dataset format, `lerobot/aloha_sim_transfer_cube_human`)
- [gym-aloha](https://github.com/huggingface/gym-aloha) (MuJoCo simulation)
