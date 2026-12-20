# Design decision: which fallback when the policy answers late? (Task 8)


## Question

When ACT's answer arrives after the 20 ms tick deadline, should the robot hold its last action ("hold") or keep executing the rest of the previous chunk ("chunk")? This matters on a real arm because it gets a command every 20 ms and cannot pause. It either freezes mid-task or keeps moving on a plan that is getting stale.

## Setup

I used ACT trained on 50 demos and ran it in simulated time. I injected latencies of 0, 20, 50, 100 and 350 ms (350 ms is about my laptop's real ACT latency), which is 0, 1, 2, 5 and 17 late ticks. Each cell has 50 episodes (seeds 1000-1049) and each fallback was run on the same seeds. A new chunk is requested after every 50 executed steps (execute_steps = 50). I measured success rate with 95% Wilson intervals and the largest jump between two ticks.

## Result


![Success and smoothness vs latency](fallback_vs_latency.png)

| Latency | Hold success | Chunk success | Winner |
|---|---|---|---|
| 0 ms | 80% | 80% | tie |
| 20 ms | 72% | 78% | tie |
| 50 ms | 82% | 84% | tie |
| 100 ms | 68% | 84% | tie |
| 350 ms | 58% | 66% | tie |

Chunk scored equal or higher at every latency, and the largest gap is at 100 ms (84% vs 68%). But the 95% intervals overlap in every row (at 100 ms, chunk is 0.71-0.92 and hold is 0.54-0.79). With 50 episodes per cell, the difference is within noise, so "tie" means the data cannot separate them. At 0 ms the two are identical because no fallback is used.

## Why

While waiting, hold repeats the last position target, so the arm stands still. Chunk executes the next rows of the old plan, so the arm keeps moving. When the new chunk arrives, both start at row k, because rows 0 to k-1 were planned for ticks that are already over. Under hold the plan moved on while the arm did not, so the commanded position jumps. At 350 ms hold's median max jump is 0.24 rad, about double chunk's 0.11 rad. Hold also freezes on 27% of ticks at 350 ms, versus 5% for chunk. The trade-off is that chunk has the larger worst case (1.07 rad vs 0.80 rad at 350 ms), because the old plan can drift far from where the arm really is.

## Decision

I would ship chunk, because it never scored lower than hold and it freezes much less. The difference is within noise at 50 episodes, so I would run more episodes (for example 200 per cell) to confirm it. On a real arm I would add a jump limit per tick (chunk's worst jump of 1.07 rad in 20 ms is unsafe), and a maximum chunk age after which the robot holds instead of following the old plan. I would also test with the real service latency and its slow moments, not only injected delays. A jump limit alone does not make hold the better choice, because it only slows the catch-up while the arm is still behind the plan. Hold with a jump limit was not tested here, so I would compare it against chunk in simulation first.


