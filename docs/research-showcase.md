# LoopLab research showcase

LoopLab asks when additional applications of a transformer block improve an answer and whether an input-based controller can spend that extra compute selectively. The project follows that question from purpose-built classifiers to a full quantized language model with depth fixed per request.

## Controlled transformers

The shared model applies a single attention and feed-forward block repeatedly, feeding its updated hidden state back through the same weights. The untied baseline applies independently parameterized blocks. Separate baseline arms control stored parameter count, effective depth, and estimated training compute. Four synthetic tasks cover cycle traversal, graph reachability, modular arithmetic, and sequence selection, with separate tests for harder queries and longer inputs.

The early cycle classifier reached 24.4% in range at three passes, up from 12.1% at one. It scored zero on 512 longer-hop cases at both three and four passes. All three-pass predictions were within the training hop range. In the three-seed follow-up, four passes improved in-range arithmetic from 45.9% to 50.8%, but accuracy on harder sequence selection fell from 46.2% to 41.4%. Both graph models fell below simple one-edge controls on in-range inputs. These comparisons show why the benchmark needs both out-of-distribution splits and cheap baselines. [Initial measurements](../results/phase1-m5-pilot.json) · [Synthetic benchmark report](phase2-benchmarks.md)

## Inkling and native request depth

The native experiments used a 17.6 GB IQ4_NL GGUF of the separate variable-loop research checkpoint `TML-d24-varloop-research`, run with patched llama.cpp on a 24 GB Apple M5. Standard Inkling 2 Mini uses three visits to the middle stack. The variable-loop research checkpoint has a different training schedule. The depth results are within-checkpoint comparisons for this quantization.

The native prototype loads the weights once and builds a fresh context and cache for each serial request. Depth stays fixed within the request. Eight valid requests at different depths matched their fixed-depth references on 192 greedy token IDs and full-logit fingerprints. The prototype rejected a depth above loaded capacity and continued serving later requests. [Checkpoint and controls](inkling-feasibility.md) · [Native validation](inkling-native-depth.md)

## Why the evaluation changed

The earliest one-letter evaluation exposed a response-channel problem. The model could spend its budget thinking before producing a visible answer. With the corrected protocol, every miss in the 180-graph sweep reached the cap. A later mixed study found that one pass at 320 tokens solved all 12 held-out cycles, while all tested depths capped on the weighted questions. Five held-out function-writing problems capped at one pass under 2,048 tokens. Fixed three solved two, and retries that matched it consumed more work. These runs motivated a common cap and short prompts whose completed answers could be graded unambiguously. [Corrected graph protocol](inkling-feasibility.md#corrected-held-out-sweep) · [Mixed-depth results](inkling-mixed-depth.md) · [Harder coding](inkling-coding-depth.md)

## Completed errors and frozen routing

The final study recorded 144 native requests across 48 distinct prompts. Pilot screening used 16 prompts, fitting used eight, calibration used eight, and held-out testing used 16. The final test contains eight conditional folds and eight Python short-circuit traces. Each prompt ran at all three depths with greedy sampling and a common 2,048-token cap. All 48 held-out requests produced a completed, parseable integer. One, two, and three passes solved 10, 15, and 16 prompts. Three passes corrected all six completed one-pass errors.

Two controllers were frozen before the test. A regression router estimated success and work using task family and input length category. A lookup router used training solve rate and work per family. Both chose one pass for folds and two for short-circuit traces. They matched the same 15 solves as fixed two at 7.3% less estimated work. The routers missed the strict target of matching the 16 solves from fixed three at lower work. A prompt-independent fixed-depth mixture matched to the routers’ estimated work would average 13.87 solves.

The hindsight oracle uses reference answers to choose among measured depths. It solved all 16 with 34.3% less estimated work than fixed three. This is a retrospective bound for the tested cases. The work proxy counts `(12 + 12 × passes) × (prompt tokens + generated tokens)` layer-token operations. Native wall time was recorded separately and depends on the runtime and machine. The test covers new inputs from two known task families on one quantized checkpoint. [Final protocol and results](inkling-completed-depth.md) · [Frozen policies](../results/inkling-completed-depth-frozen.json) · [Held-out requests](../results/inkling-completed-depth-test.json) · [Policy analysis](../results/inkling-completed-depth-evaluation.json)
