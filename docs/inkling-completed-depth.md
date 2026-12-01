# Can deeper Inkling passes fix completed errors?

In the [previous routing study](inkling-mixed-depth.md), one pass already gave the cheapest correct answers on cycle traversal. The weighted questions reached the cap at every tested depth. This study tests shorter problems with a larger generation allowance and separates incorrect completed answers from truncation.

## Protocol

Use the pinned IQ4_NL variable-loop research checkpoint and the same [native runtime](inkling-native-depth.md) for every request. Run one, two, and three passes with greedy decoding, thinking effort 0.2, a 2,048-token generation cap, and a 2,560-token context. The collector randomizes the depth order within each question and initializes a fresh context for each request. It saves each completed request so an interrupted run can resume with the same settings.

| Pilot family | Task |
| --- | --- |
| Fold | Trace a short conditional sum in Python. This is the shallow control. |
| Floor | Trace updates using Python floor division and modulo with negative operands. |
| Alias | Track a shared list, a snapshot, and a new reference after rebinding. |
| Registers | Follow branch-dependent simultaneous and sequential assignments. |
| Routes | Find the minimum path weight on a small layered graph. |

The generator renders original, seeded questions. Each has a single integer answer. Tests independently execute the authored Python snippets and exhaustively enumerate the small graphs to check the reference labels. A completed output must reach the end-of-generation token and parse as an integer. The analysis records correct integers, wrong integers, unparseable completions, and capped generations separately. A completed-error correction requires a wrong integer at one pass and a correct integer at two or three passes on the identical prompt and budget.

## Freeze and evaluate

Pilot two questions per family. Keep fold and at most two stress families. To retain a stress family, require parseable completions on at least two thirds of its requests and a completed one-pass error corrected by a deeper pass. Rank the qualifying families by the number of these corrections, then by wrong-integer count. If the initial pilot finds no qualifying family, screen signed bitwise arithmetic, Python short-circuit evaluation, and shortest-route tie counting using the same protocol. Start held-out evaluation once the pilot identifies a qualifying family. Pilot questions are excluded from all later splits.

For each selected family, use four fresh questions to fit the policies, four different questions for calibration, and eight held-out questions for evaluation. The cases share task templates across splits, with different inputs and checked prompt uniqueness. This measures in-family generalization. Select the fixed reference on the calibration split by highest accuracy and then lowest work. Freeze the following policies before collecting the test requests.

- A regression router estimates success probability and compute separately for each depth from the task family and input length category. It chooses the lowest estimated cost above a calibrated probability threshold.
- A lookup router uses the training results to trade off solve rate against work per family. Calibration chooses its work penalty.

The selected routers must match the fixed reference's solve count on calibration. Compare held-out results with every fixed depth, with the best fixed depth on the held-out data, and with the strongest compute-matched random mixture of the fixed policies. The random mixture ignores the prompt. Also report an oracle frontier and the maximum possible savings on the specific cases solved by the best fixed setting. Each policy uses one request at the selected depth. Its replay uses the exact measured prompt, depth, and cap.

Estimated work is `(12 + 12 × passes) × (prompt tokens + generated tokens)`. It counts layer-token operations and charges truncated generations. Wall time is measured separately. The study asks whether the measured action grid contains both a case where one pass is cheapest among correct depths and a completed one-pass error that a deeper pass corrects. The controller succeeds if it finds cheaper correct responses while matching or improving the strongest fixed baseline's held-out solve count. Report work changes on shared solves and joint failures separately.

## Initial pilot

All ten prompts finished correctly at all three depths. One example showed why realized compute can differ even when accuracy ties. On `pilot-alias-02`, one pass used 1,750 generated tokens and 45,936 layer-token operations. Two passes used 1,075 generated tokens and 44,604 layer-token operations. Three passes used 1,019 generated tokens and 56,784 layer-token operations. The swap guard interrupted the first session and collection resumed from the last saved request. [Measured initial pilot](../results/inkling-completed-depth-pilot.json)

The extension found two completed-error corrections in Python short-circuit tracing. All six requests in this table reached the end-of-generation token with the same 2,048-token cap. [Measured pilot extension](../results/inkling-completed-depth-pilot-extension.json)

| Pilot question | Verified answer | One pass | Two passes | Three passes |
| --- | ---: | --- | --- | --- |
| `pilot-short_circuit-01` | `-15` | `-3` in 751 tokens | `-3` in 723 tokens | `-15` in 942 tokens |
| `pilot-short_circuit-02` | `-26` | `-32` in 1,346 tokens | `-26` in 1,082 tokens | `-26` in 1,111 tokens |

Of the 18 extension requests, 12 were correct, four returned wrong integers, and two hit the cap. Both caps occurred on the same bitwise question, which returned a wrong integer at one pass. The plan retained fold and short circuit. [Frozen family selection](../results/inkling-completed-depth-plan.json)

## Training and calibration

One pass solved 6/8 training questions. Two and three passes both solved 8/8. In calibration, one pass solved all four folds and missed all four short-circuit tasks with completed wrong integers. Two and three passes both solved 8/8. Calibration selected fixed two passes as the reference.

Both frozen routers selected one pass for folds and two passes for short-circuit tracing, independent of the input-length category. They matched the reference's 8/8 calibration score and reduced mean estimated work from 24,844.5 to 22,972.5 layer-token operations, a 7.5% savings. Training and calibration records were complete and the policies were frozen before the first test request. [Training and calibration measurements](../results/inkling-completed-depth-training.json) · [Frozen routers](../results/inkling-completed-depth-frozen.json)

## Held-out results

All 48 held-out requests completed with parseable integers. Every depth solved all eight folds. On the eight short-circuit questions, one pass solved two, two passes solved seven, and three passes solved eight. Two passes corrected five completed one-pass mistakes. Three passes corrected all six.

| Policy on 16 held-out questions | Correct | Mean estimated work | Mean native seconds |
| --- | ---: | ---: | ---: |
| Fixed one pass | 10/16 | 15,093.00 | 20.39 |
| Fixed two passes | 15/16 | 22,315.50 | 29.11 |
| Fixed three passes | 16/16 | 30,873.00 | 40.12 |
| Frozen regression and family lookup | 15/16 | 20,690.25 | 27.38 |
| Cheapest correct depth in hindsight | 16/16 | 20,268.75 | — |

The routers matched fixed two passes on the same 15 correct answers with 7.3% less estimated work. Savings on those 15 shared solves were 8.1%. A prompt-independent mixture of fixed depths at the routers' cost would average 13.87 correct answers. Fixed three passes solved one more question than either router, so the strict accuracy target was missed.

The hindsight policy solved all 16 using 34.3% less estimated work than fixed three and 2.0% less than the routers. It changed three of their choices. On `test-short_circuit-04`, it selected three passes, which returned `2` after one and two passes had returned `3` and `5`. On `test-short_circuit-02` and `test-short_circuit-08`, it selected cheaper one-pass answers that were already correct. These three inputs have the same family and input length, so the frozen routers have identical features for them. The oracle uses the reference answer to pick each action. Its result quantifies the remaining opportunity for a finer routing signal on this task mix.

The request times are measured native calls assembled under each fixed or routed policy. The study measures 16 seeded test questions from two known templates on one quantized checkpoint. [Held-out measurements](../results/inkling-completed-depth-test.json) · [Held-out policy analysis](../results/inkling-completed-depth-evaluation.json)

## Reproduce

Use the pinned executable and model from the [native runtime guide](inkling-native-depth.md). Set `INKLING_DEPTH_BINARY` and `INKLING_RESEARCH_GGUF`, then run this command from the repository root. It saves the initial pilot, any extension, the selected families, the training measurements, the frozen policies, and the held-out results when each stage completes.

```bash
bash scripts/run_inkling_completed_study.sh \
  "$INKLING_DEPTH_BINARY" "$INKLING_RESEARCH_GGUF" runs/completed-depth runs/completed-depth-logs
```
