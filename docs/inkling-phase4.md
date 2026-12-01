# Inkling Phase 4 pilot

This pilot uses the variable-pass TML-d24-varloop-research checkpoint through the pinned IQ4_NL GGUF and llama.cpp build b12651. The research checkpoint shares part of its training with Inkling 2 Mini and was post-trained at three passes. The production Inkling 2 Mini uses a fixed depth. [Research model card](https://thinkingmachines.ai/model-card/tml-d24-varloop-research/) · [GGUF model card](https://huggingface.co/ggml-org/TML-d24-varloop-research-GGUF)

## Protocol

- **Budget.** Run one Metal slot with 4,096 tokens of context, greedy decoding, low reasoning effort, prompt caching off, and context shifting off. Count the rendered prompt and leave 16 tokens of headroom. The request budget is the remainder of the slot. Rerun up to two of the old 192-token cap hits per depth, selected by case ID. The historical samples were batched in a smaller context, so this arm is a paired recovery diagnostic on selected failures.
- **Graph traversal.** Generate two fresh 12-node directed cycles per hop count from one through six. Exclude graph identities from the earlier Inkling sweeps and validation set. Shuffle the edges of the first graph in each hop stratum a second time, maintaining the graph, start, target, and prompt wording.
- **Arithmetic.** Evaluate three integer chains of four, six, and nine operations. Use an exact integer reference, including floor division and positive modulo.
- **Coding.** Generate one Python function per prompt with no imports or classes. Score a whole task as correct only when every hidden test passes. Each problem has 23–26 deterministic tests, including edge cases, seeded random inputs, and larger stress inputs. The sandbox runner checks syntax and supported operations, restricts builtins, and executes in an isolated macOS subprocess with CPU and wall-time limits. Generated code sees only the individual test inputs. The tests cover four stand-alone functions, and the largest input is 20,000 elements.
- **Replay.** Fit the hop router on 120 historical graphs and select its threshold on a separate 60-graph calibration split. It receives only the requested hop count. In calibration, allow at most one fewer correct answer than fixed three passes and minimize estimated work. Freeze the router before evaluation on the 12 fresh originals. This tests transfer from a 192-token calibration regime to the higher-budget regime.

## Depth policies

The hop router chooses between one and three passes before generation. The retry policy starts with one and reruns the whole request at three if the one-pass output is incomplete or does not parse. A valid-looking incorrect answer will pass that gate. Direct and retry policies are replays over independently measured outputs. The retry is charged for both calls when triggered.

The random baseline picks a depth independently of the prompt. Its probability of choosing three is interpolated between the fixed policies to match the adaptive policy's measured average estimated work. Its expected accuracy is a descriptive baseline for this test set. The oracle uses the known answers to pick the cheapest correct result among the two observed depths, or the cheaper attempt if neither is correct. It represents an optimistic reference that excludes the cost of finding that answer.

Estimated work is `(12 + 12 × passes) × (prompt tokens + completion tokens)`. The twelve outer layers are evaluated once and the twelve shared layers once per pass. Work omits memory movement, attention-length effects, and model loading. Generation seconds are measured per request and summed in replay. A real single-server depth switch would also incur model startup because the current GGUF runtime sets pass count at load. Greedy answer-token log probabilities in the local smoke test saturated at 1.0, so the retry uses observable completion and formatting rather than that signal. [Runtime controls](https://huggingface.co/ggml-org/TML-d24-varloop-research-GGUF#notes)

## Measured results on the 24 GB M5

The main run completed 57 requests with generation caps of 3,957–3,995 tokens. It used one slot at a time and one model process per depth. The table reports exact-match or full-test-pass counts and median request latency.

| Task | One pass | Three passes | Median seconds, one / three |
| --- | ---: | ---: | ---: |
| Graph traversal, original order | 12/12 | 12/12 | 3.66 / 8.39 |
| Integer arithmetic chains | 3/3 | 3/3 | 3.85 / 8.96 |
| Python function writing | 4/4 | 4/4 | 14.48 / 21.15 |

All 98 hidden Python checks passed at each depth. The tasks covered interval merging, longest budget window, stable frequency ranking, and minimum coins. Median generation fell from 548 to 367 tokens at three passes, with higher latency on every task. The final grader reran the saved candidates after admitting ordinary pure-Python operations such as `map`, `float`, and `dict.fromkeys` and adding six stress cases. The candidate text and generation measurements are unchanged.

All six paired reshuffles kept the same answer at each depth. One reshuffle increased one-pass generation by 65 tokens. Across six pairs, the mean change was +6.8 tokens at one pass and −5.7 at three. All seven sampled historical cap hits were answered correctly on retry, including four that generated more than 192 tokens. The other three completed in fewer than 192 on this run. The historical and new runs differ in context and batching, so those retries alone cannot isolate the effect of the cap.

| Graph policy | Correct | Mean passes spent | Mean layer-token applications |
| --- | ---: | ---: | ---: |
| Fixed one | 12/12 | 1.00 | 5,890 |
| Fixed three | 12/12 | 3.00 | 10,824 |
| Hop router | 12/12 | 1.67 | 7,916 |
| Work-matched random for the router | 12/12 expected | 1.82 | 7,916 expected |
| Retry on incomplete or malformed output | 12/12 | 1.00 | 5,890 |
| Cheapest-correct oracle | 12/12 | 1.00 | 5,890 |

The router learned to choose three passes for five- and six-hop inputs. It used 27% less estimated work than fixed three and 34% more than fixed one on the fresh graphs. The retry gate never fired. Fixed one matched the oracle on this high-budget test, so this pilot found no gain from adaptive depth. The recorded server startups took 1.8–13.9 seconds and are excluded from the replay comparison.

[Per-request measurements](../results/inkling-phase4-m5.json) · [Policy analysis](../results/inkling-phase4-analysis.json)

### Local context and paired cap controls

At three passes with one Metal slot, 8,192 and 16,384 context tokens both supported a successful control request. At 32,768, Metal ran out of memory on the first decode request. The 16,384-token configuration is the largest verified setting in these probes. The actual test completions used a small fraction of that capacity, so sustained long-context throughput remains unmeasured.

At the verified 16,384-token setting, change only the generation cap and keep the problem, server, seed, and reasoning effort fixed. Interval merging reached 192 generated tokens without a final answer. With a cap of 16,246 it finished in 330 tokens and passed all 23 tests. A historical three-pass graph cap hit answered correctly in 163 tokens under both new cap settings. This shows that a cap alone explains the controlled coding truncation, while the historical graph runs also differ in execution conditions. [Context probes and paired cap controls](../results/inkling-phase4-budget-diagnostic.json)

### Next experiment

Use harder graphs and more demanding Python tasks to obtain paired outcomes where depth can change correctness. Compare equal generation caps and equal estimated work budgets to test whether spending compute on extra passes beats giving one pass more tokens. Fit depth selection on calibration data. For coding, try a retry policy that checks an inexpensive public test set and score it on a separate hidden test set. A backend that can change depth per request would let us time the real policy without a checkpoint reload.

## Reproduce

Use the verified [checkpoint and runtime setup](inkling-feasibility.md) on macOS. Set the shell variables to the paths of the pinned files and run from the repository root.

```sh
python scripts/benchmark_inkling_phase4.py \
  --server "$INKLING_LLAMA_SERVER" --model "$INKLING_RESEARCH_GGUF" \
  --output runs/inkling-phase4-m5.json --logs runs/inkling-phase4-logs

python -m looplab.inkling_policies \
  --historical results/inkling-corrected-m5-sweep.json \
  --measured runs/inkling-phase4-m5.json \
  --output runs/inkling-phase4-analysis.json

python scripts/probe_inkling_context.py \
  --server "$INKLING_LLAMA_SERVER" --model "$INKLING_RESEARCH_GGUF" \
  --output runs/inkling-phase4-budget-diagnostic.json --logs runs/inkling-phase4-logs
```

The runner checks the model file hash, verifies the loaded depth and context, and saves after each answer. Rerun the command with the same output path to resume. The pilot requires macOS for its isolated coding grader. The small model, dashboard, and CPU tests remain usable without Inkling weights.
