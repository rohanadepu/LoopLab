# Can a learned router beat the best fixed Inkling setting?

The [previous controller](inkling-learned-controller.md) cut estimated work against three passes. One pass with a 320-token cap matched its 30/30 accuracy and spent less. This experiment gives the router problems with longer paths and a separate task that requires comparing alternatives.

## Benchmark

| Task | Questions | What the model must do |
| --- | ---: | --- |
| Short cycle | 10 | Follow 2–6 hops on a shuffled 12-node directed cycle. |
| Long cycle | 10 | Follow 8–10 hops on a shuffled 12-node cycle. |
| Large cycle | 10 | Follow 12–17 hops on a shuffled 20-node cycle. |
| Weighted shortest path | 12 | Find the minimum weight and count paths attaining that weight in a shuffled layered graph. |

The cycle benchmark uses 12 fitting, 6 calibration, and 12 held-out graphs. The weighted extension adds 4 graphs to each split. We seed both generators and split by graph identity before scoring. The cycle generator excludes graph identities from earlier runs. A direct walk gives cycle labels. Dynamic programming gives weighted labels by updating each node with its best incoming path weight and the sum of the counts for tied predecessors.

Measure every question at one, two, and three passes on the same [native runtime](inkling-native-depth.md) and full IQ4_NL research checkpoint. Each request starts with a fresh context and uses greedy decoding with a 512-token generation cap, a 1,024-token context, and thinking effort 0.2. A solve requires a completed visible answer that matches the expected node or both expected integers. The raw report includes measured wall time and token counts. Caps of 192, 256, 320, and 384 score prefixes of the recorded sequence. For the cycle-only and weighted runs, selected live confirmations rerun predetermined held-out cases at the actual cap chosen by each router.

## Router and fixed comparisons

- **Regression.** For each action, fit a ridge logistic model for success probability and a ridge regression for realized work. Inputs are the requested hops, edge count, first outgoing edge position, and task family. Choose the cheapest action above a threshold, with a calibration-selected fixed setting as fallback.
- **Task lookup.** Learn a setting per task stratum from observed training success and a work penalty. Choose the penalty on calibration cases. The cycle strata are derived from the node and hop counts, with the weighted task supplied as its own category.
- **Fixed.** Evaluate all 15 combinations of 1–3 passes and the five token caps. Select the deployed fixed baseline on calibration data by highest solve count and then lowest work. Also report the strongest fixed policy on the held-out split and the cheapest fixed setting that matches each router's held-out accuracy. The latter two are retrospective comparisons.
- **Oracle.** For each possible total solve count, calculate the least work any per-question assignment could spend with access to all outcome labels. Also calculate the least work to preserve every case solved by the strongest fixed policy. These give upper bounds on possible savings within the tested action grid.

Use `(12 + 12 × passes) × (prompt tokens + generated tokens)` as a work proxy. It charges generated tokens even when an answer hits the cap. This proxy counts layer-token operations and omits effects such as attention cost at different context lengths and hardware utilization. Longer token caps cost the same when the response finishes below both caps. Report paired bootstrap intervals for work and accuracy among the sampled cases. With four held-out questions per task, these intervals are descriptive and poor at detecting rare differences.

## Cycle results

On the M5 MacBook Air, Inkling solved all 30 cycles with one pass, all 30 with two passes, and all 30 with three passes at the 512-token cap. On the ten 20-node cycles the model generated an average of 303, 249, and 258 tokens at one, two, and three passes. Median measured request time was 16.3, 19.5, and 23.2 seconds, respectively.

| On 12 held-out cycles | Solved | Mean estimated work |
| --- | ---: | ---: |
| Fixed one pass, cap 192 | 6/12 | 6,858 |
| Fixed one pass, cap 256 | 9/12 | 7,432 |
| Fixed one pass, cap 320 | 12/12 | 7,482 |
| Fixed two passes, cap 320 | 12/12 | 10,599 |
| Fixed three passes, cap 320 | 12/12 | 14,124 |
| Regression router | 12/12 | 7,482 |
| Task lookup | 12/12 | 7,482 |
| Hindsight assignment | 12/12 | 7,482 |

The validation-selected fixed setting was one pass at 384, which had identical realized work to the one-pass 320-token setting on the held-out split. Regression varied the token cap but always chose one pass. A fixed one-pass setting already reached the minimum measured cost of a correct answer for every held-out cycle. Five direct requests at the routers' selected settings reproduced the replayed correctness and token counts. [Native cycle measurements](../results/inkling-mixed-depth-live.json) · [Cycle analysis](../results/inkling-mixed-depth-evaluation.json)

## Weighted extension results

All 36 weighted requests reached 512 generated tokens without completing. One, two, and three passes each solved zero of the 12 weighted graphs. These are censored generations. They establish performance under the cap and leave open what the model could do with longer generations. The direct weighted confirmation at the selected 384-token cap also matched the replay.

A matched-budget diagnostic reran `weighted-09` at each depth with an 848-token cap, the remaining space after its 176-token prompt in the configured 1,024-token context. All three requests reached that cap without completing. This single-case diagnostic is separate from the accuracy totals. One cold start during the diagnostic triggered the swap guard. Resuming completed the remaining requests with the same checkpoint, binary, and settings.

| On 16 held-out cycle and weighted questions | Solved | Mean estimated work |
| --- | ---: | ---: |
| Strongest fixed on this split, one pass at 320 | 12/16 | 8,731.5 |
| Validation-selected fixed, one pass at 384 | 12/16 | 9,115.5 |
| Regression router | 12/16 | 9,115.5 |
| Task lookup | 12/16 | 9,115.5 |
| Hindsight assignment preserving those solves | 12/16 | 7,963.5 |

Both routers matched the calibration-selected fixed setting. They spent 4.4% more than the strongest held-out fixed setting, with a descriptive paired interval of 4.2% to 4.6%. The difference came from spending 384 instead of 320 tokens on all four unsolved weighted questions. Both routers found the cheapest correct measured action for each of the 12 solved cycles, which fixed one at 320 achieved as well.

The hindsight assignment saved 8.8% against one pass at 320 entirely by capping the four unsolved weighted questions at 192. No setting in this grid answered any of those questions correctly. A useful follow-up workload needs a mix of cases whose cheapest successful actions differ, verified at a budget where some shallow and some deeper requests finish. [Native weighted measurements](../results/inkling-weighted-depth-live.json) · [Combined analysis](../results/inkling-mixed-depth-extended.json)

## Reproduce

Set `INKLING_DEPTH_BINARY` and `INKLING_RESEARCH_GGUF` as described in the [runtime guide](inkling-native-depth.md). Run these commands with the repository installed and the current working directory at its root.

```sh
python scripts/benchmark_inkling_mixed_depth.py \
  --binary "$INKLING_DEPTH_BINARY" --model "$INKLING_RESEARCH_GGUF" \
  --output runs/cycle-depth-live.json --logs runs/cycle-depth-logs

python -m looplab.mixed_depth --live runs/cycle-depth-live.json \
  --output runs/cycle-depth-analysis.json

python scripts/benchmark_inkling_mixed_depth.py --weighted \
  --binary "$INKLING_DEPTH_BINARY" --model "$INKLING_RESEARCH_GGUF" \
  --output runs/weighted-depth-live.json --logs runs/weighted-depth-logs

python -m looplab.mixed_depth --live runs/cycle-depth-live.json \
  --additional runs/weighted-depth-live.json --output runs/extended-depth-analysis.json
```

To repeat the selected live actions, rerun the cycle collector with `--confirm runs/cycle-depth-analysis.json`. Rerun the weighted collector with `--confirm runs/extended-depth-analysis.json` to verify selected weighted actions and repeat the matched-budget diagnostic. Keep the output path the same as the corresponding collection command. Collection resumes pending measurements after an interruption. Analysis records a digest of each measurement set. Confirmation adds separate records to the same report.
