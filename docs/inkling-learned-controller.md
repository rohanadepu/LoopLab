# Learning how much compute to spend on an Inkling request

This experiment fits a prompt-only controller for directed graph traversal. It uses the full IQ4_NL Inkling research checkpoint through the [request-local native runtime](inkling-native-depth.md). The controller chooses a loop count and generation cap before decoding.

## What the controller learns

For each of 12 settings, train a ridge-regularized logistic model to estimate the chance of a correct, completed answer and a ridge regressor to estimate work. The action grid combines 1, 2, and 3 passes with generation caps of 96, 128, 160, and 192 tokens. Input features are the requested hop count, its squared centered value, and the position of the start node's outgoing edge in the supplied list. The controller uses neither the graph answer nor model outputs at decision time.

Pick the cheapest estimated setting above a success threshold. If all predictions fall below the threshold, use three passes and a cap of 192. Choose the threshold on calibration cases by minimizing work while matching the fixed three-pass solve count. The threshold is a decision parameter selected from observed calibration performance. It carries no per-question accuracy guarantee.

Estimated work is `(12 + 12 × passes) × (prompt tokens + generated tokens)`. Count tokens actually generated, including the tokens spent in a truncated answer. The policy uses one model call per question. Live confirmation measures time spent by the controller separately from inference.

## Evaluation design

- **Historical split.** Split the 180 previously measured graphs by canonical graph identity and hop count. Use 90 for fitting, 42 for threshold selection, and 48 for retrospective testing. Freeze the learned coefficients and threshold before scoring the fresh run.
- **Prospective split.** Sample 30 new 12-node cycles with five examples per hop count from one through six. Exclude graphs from the earlier sweeps and validation runs. Measure every case at all three depths with a 320-token cap on the same local runtime. Score a completed visible node letter by exact match.
- **Greedy prefixes.** A lower cap truncates the observed greedy sequence at that token count. A replay counts success only when the recorded answer ended correctly within the lower cap. Confirm replay by running the frozen controller with its actual cap on six predetermined cases, one per hop count.
- **Comparisons.** Include the fixed-depth budget grid, the earlier hop-count heuristic, depth-only and budget-only ablations, and an oracle that can see all measured outcomes. The stronger fresh fixed baselines include a 320-token cap. The learned action grid ends at 192 because the historical measurements end there. Use paired bootstrap resampling within hop strata for descriptive accuracy and work differences.

Raising a cap costs nothing on a completion that finishes below the original cap. A smaller cap at a fixed depth saves work by stopping an unfinished generation. To save work while preserving solves, a controller must mostly avoid cutting off answers that would have succeeded.

## Results

The controller selected an operating threshold of 0.87. On the 48-case historical test split it solved 47 cases versus 48 for fixed three at 192, while reducing estimated work by 38%. The descriptive paired accuracy difference was −2.1 percentage points, with a 95% bootstrap interval from −6.25 to 0 points.

| Policy on fresh graphs | Solved | Mean estimated work |
| --- | ---: | ---: |
| Fixed three, cap 192 | 30/30 | 10,446 |
| Earlier hop-count rule | 30/30 | 7,658 |
| Learned depth and cap | 30/30 | 6,703 |
| Fixed one, cap 192 | 29/30 | 5,713 |
| Fixed one, cap 320 | 30/30 | 5,732 |
| Hindsight oracle over the measured grid | 30/30 | 5,732 |

The learned policy used 35.8% less estimated work than fixed three. It used 16.9% more work than fixed one with a 320-token cap at the same observed accuracy. Fixed one with the larger cap matched the cheapest correct measured work on every graph. The larger cap improved fixed one's solve count by one for a 0.34% increase in mean estimated work.

The controller selected one pass on 23 cases, two on four, and three on three. The depth-only ablation selected the same depths and spent the same amount. Cutting the budget at fixed three also left realized work unchanged. The measured savings relative to fixed three came from choosing shallower depths. All six direct controller requests reproduced their replay outcomes and token counts. Median controller latency across those requests was 0.69 ms.

The direct cap diagnostic reran the one case solved by fixed one at 320 and missed at 192. With the same one-pass configuration, it reached the 192-token cap without a completed answer. Given a 320-token cap, it correctly answered `J` in 216 tokens. This diagnostic was selected based on the paired results and excluded from the accuracy totals.

The result establishes that a fitted controller can choose cheaper settings than the deep default in this task family. The larger-cap baseline sets a stronger standard. Within this grid, even hindsight had no compute left to save on these fresh graphs at 30/30. The experiment measures allocation inside Inkling on short, structured inputs. A deterministic walk solves the underlying task directly.

[Frozen fit and historical split](../results/inkling-learned-controller-trained.json) · [Native measurements](../results/inkling-learned-controller-live.json) · [Prospective comparison](../results/inkling-learned-controller-evaluation.json)

## Reproduce

From the repository root, build the native executable as described in the [runtime guide](inkling-native-depth.md). Set `INKLING_DEPTH_BINARY` and `INKLING_RESEARCH_GGUF` to the executable and checkpoint paths.

```sh
python -m looplab.learned_depth --historical results/inkling-corrected-m5-sweep.json \
  --output runs/controller-trained.json

python scripts/benchmark_inkling_controller.py --binary "$INKLING_DEPTH_BINARY" \
  --model "$INKLING_RESEARCH_GGUF" --output runs/controller-live.json --logs runs/controller-logs

python scripts/benchmark_inkling_controller.py --binary "$INKLING_DEPTH_BINARY" \
  --model "$INKLING_RESEARCH_GGUF" --output runs/controller-live.json --logs runs/controller-logs \
  --confirm-policy runs/controller-trained.json

python -m looplab.learned_depth --historical results/inkling-corrected-m5-sweep.json \
  --frozen runs/controller-trained.json --live runs/controller-live.json \
  --output runs/controller-evaluation.json
```

Collection saves each completed request and resumes missing pairs. Confirmation runs the selected requests on one loaded model. The serialized controller contains the feature names, coefficients, and threshold.
