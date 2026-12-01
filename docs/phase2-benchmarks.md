# Phase 2 controlled benchmarks

LoopLab trains the shared and untied classifiers from scratch on four synthetic tasks. The study varies inference depth within the same checkpoint, compares different training regimes, and tests harder queries and longer inputs separately.

## Measured results on the M5

The full run trained 60 models across four benchmarks, three seeds, and five training arms. Each accuracy cell shows the mean across seeds for one versus four applications of the same variable-depth checkpoint.

| Benchmark | In range, 1 → 4 | Harder, 1 → 4 | Longer input, 1 → 4 |
| --- | ---: | ---: | ---: |
| Cycle traversal | 15.9% → 17.4% | 5.5% → 5.7% | 11.5% → 13.2% |
| Graph reachability | 49.1% → 50.6% | 49.7% → 52.1% | 50.5% → 50.4% |
| Arithmetic chain | 45.9% → 50.8% | 19.4% → 23.7% | 27.2% → 26.4% |
| Sequence selection | 99.2% → 99.9% | 46.2% → 41.4% | 80.3% → 82.6% |

- **Arithmetic showed the clearest in-range benefit.** Four applications improved accuracy by 4.9 percentage points, with a paired 95% interval of 1.3 to 8.9 points. The untied equal-depth arm reached 65.5% and the untied training-compute match reached 54.9%. On longer inputs, the first-operation shortcut reached 47.7%.
- **Harder sequence selection favored fewer applications.** Four applications lost 4.8 points versus one, with a paired interval of −8.3 to −1.6 points. In-range accuracy had already reached 100.0% at two applications when rounded to one decimal place.
- **The graph results give weak evidence for deeper loops in this training regime.** The in-range one-edge and direct-edge controls scored 33.3% and 66.7%, respectively. The shared cycle and reachability models fell below those controls. Harder cycle traversal remained close to uniform guessing at 5.0%, and reachability remained close to its 50.0% chance rate.
- **Six applications produced no clear in-range lift over four.** At batch size one for shorter arithmetic inputs, the median across training seeds increased from 0.53 ms at one application to 0.86 ms at four and 1.20 ms at six. Estimated forward work was 0.39, 1.55, and 2.33 MFLOPs per example.

The intervals are exploratory and describe one dataset and training budget. Additional applications have different effects across tasks and evaluation splits. The measured pilot supports a task-specific depth policy as a hypothesis for fresh evaluation.

[Summary JSON](../results/phase2-m5/summary.json) · [Cases](../results/phase2-m5/cases.parquet) · [Predictions](../results/phase2-m5/predictions.parquet) · [Query activations](../results/phase2-m5/activations.parquet)

## Dataset design

| Benchmark | Target | Difficulty | Training → longer input body | Shortcut control |
| --- | --- | --- | --- | --- |
| Cycle traversal | Node reached by following the directed edges | Hops | 12 → 18 nodes | Follow one edge |
| Graph reachability | Whether the queried nodes share a directed component | Distance in positive cases | 12 → 18 nodes | Check for a direct edge |
| Arithmetic chain | Result after applying the requested prefix of modular additions and multiplications | Operations | 6 → 10 instructions | Apply the first instruction |
| Sequence selection | Rank-order element with duplicates counted | Rank | 12 → 18 values | Select the minimum |

The graph tasks draw from a fixed vocabulary of 20 node labels and shuffle edges. Reachability uses two disjoint cycles of equal size. Each difficulty stratum alternates a reachable target at that distance with an unreachable target chosen at the corresponding offset in the other cycle. Distance is a sampling label for negative examples. Arithmetic results are modulo five. Instructions after the requested prefix act as distractors. Sequence values are integers from zero through seven.

All tasks encode difficulty as three binary token positions before a final query pair. Body rows and queries use two role embeddings. In cycle traversal and arithmetic the final query's first token gives the starting value. Reachability uses both tokens for source and destination. Sequence selection uses the query as a readout marker. The token vocabulary uses IDs 20 and 21 for zero and one and ID 22 for the marker. The arithmetic operator IDs are 5 for addition and 6 for multiplication.

Training and the in-range test use difficulty 1–3 at the shorter length. The difficulty test uses 4–5 at the shorter length. The length test uses 1–3 at the longer length. Fixed sinusoidal positions let the model process genuinely longer, unpadded sequences with positions defined beyond the training range. The binary query patterns and target distribution can also change with difficulty. Longer groups change the amount of graph, program, or sequence context while holding the requested operation count or rank fixed.

A stable hash assigns canonical groups to training, validation, or test before training. Groups are based on the directed edge set, ordered instruction program, or sequence multiset. Identical groups stay together regardless of query, edge order, or sequence presentation. The runner keeps each sampled group unique across its splits. The fixed dataset is shared by all models and training seeds. Symbolic solvers give exact targets. Results include the benchmark shortcut, a majority predictor fit only on training data, and the expected uniform-guess rate.

## Model comparisons and measurements

- The variable-depth model samples one of one through four applications per batch. Its checkpoint is evaluated at one, two, three, four, and six applications. Six is outside the training schedule.
- The fixed-depth shared model trains at four applications with the same number of updates. This controls the training schedule while exposing its different cumulative matmul budget. Its checkpoint is evaluated at the same depths as the variable-depth model.
- The untied arms match the shared model's stored parameter count, maximum effective inference depth, or estimated forward-matmul training budget. Training steps, parameter counts, and examples seen are recorded per arm.
- Accuracy is exact match per sample. Comparisons use a paired percentile bootstrap that resamples training seeds and cases, with case sampling stratified by difficulty. The seed intervals describe variability around one fixed training corpus and three training seeds.
- Forward latency measures warmed model calls and synchronizes device work. It excludes host-to-device transfer and label decoding. Profiles report median, p95, throughput, and dense matmul FLOPs by input length and batch size. FLOPs are estimates with a multiply-add counted as two operations.
- CUDA can report an allocator peak and its increment above the warmed baseline. Metal records live tensor and process driver allocation snapshots after the timed loop. The Metal driver number includes allocator and framework caches. The peak fields are null for Metal and CPU. [PyTorch MPS memory APIs](https://docs.pytorch.org/docs/2.15/mps.html) · [CUDA memory APIs](https://docs.pytorch.org/docs/2.15/cuda.html)

## Reproduce

Install LoopLab from the repository root, then run the full research configuration on Apple Silicon. Use the smoke configuration and CPU device for a quick pipeline check.

```sh
python -m pip install -e '.[dev]'
python -m looplab.phase2 --config configs/phase2-smoke.toml --device cpu --output runs/phase2-smoke
python -m looplab.phase2 --config configs/phase2.toml --device mps --output runs/phase2-m5
```

Use `--device auto` on a supported CUDA runtime. From the checkout in Colab or Kaggle, run `!bash scripts/run_colab.sh --phase2`. The destination is a new result directory. The CLI stages exports and publishes them together after a successful run.

## Result format

| File | Contents |
| --- | --- |
| `summary.json` | Version, measured provenance, device and source fingerprint, resolved config, trained instance metadata, exact accuracy counts, shortcut controls, synchronized latency and memory metrics, and paired intervals |
| `cases.parquet` | Evaluation split, difficulty, sequence length, canonical group, serialized token pairs, and exact target keyed by sample ID |
| `predictions.parquet` | Target, predicted label, correctness, trained instance ID, and application count for each evaluated sample |
| `activations.parquet` | Detached query-position vectors after each application for a small fixed subset of variable-depth in-range cases |

Join the Parquet tables on `sample_id`. Prediction rows add `checkpoint_id` and `applications` to identify a particular model output. Query vectors are raw activations for later visualization. A projection can show geometric patterns and cannot establish the algorithm used by the model. [Apache Arrow Parquet documentation](https://arrow.apache.org/docs/python/parquet/parquet.html)

## What the depth replay found

LoopScope includes an exploratory rule that chooses the shallowest trained depth within two percentage points of the best validation accuracy for each difficulty. The rule falls back to four passes for difficulty levels absent from validation. The test results reuse the same measured variable-depth checkpoints. Forward work is estimated per case and the replay has no measured controller latency.

| Sequence selection split | Fixed four | Validation rule | Estimated work saved |
| --- | ---: | ---: | ---: |
| In range | 1,151/1,152 (99.91%) | 1,151/1,152 (99.91%) | 66.6% |
| Longer input | 952/1,152 (82.64%) | 932/1,152 (80.90%) | 66.7% |

An exploratory equal-budget check shuffled the rule's chosen depths among cases separately for each training seed. Each of 2,000 draws kept the same depth histogram and total estimated work within the split. With shuffle seed 20261123, in-range sequence selection averaged 99.48% across the shuffles, with a central range of 99.31–99.74%. On longer inputs, shuffling averaged 81.02% with a range of 80.47–81.51%. In-range arithmetic averaged 47.98% at the matched shuffled budget versus 47.83% for the rule.

The next controlled comparison should use fresh graphs or sequences for controller training, calibration, and final evaluation. Compare the difficulty rule with fixed and randomized policies at the same mean compute and add a hindsight oracle. An early-exit candidate can use the classifier's confidence after each pass and resume from the current hidden state. Measure the cost of the readout, decision, and batching alongside accuracy. The graph tasks also warrant an edge-order invariance test and a comparison with their simple one-edge heuristics before controller training.
