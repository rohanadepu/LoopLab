# Adaptive depth for harder coding with Inkling

This experiment uses the same quantized variable-loop research checkpoint and llama.cpp build as the [Phase 4 pilot](inkling-phase4.md). It adds more demanding Python function writing and tests depth selection before, after, and between model calls.

## Coding protocol

Eight original problem specifications include signed shortest windows, scheduling with a tie-break, shortest common supersequences, obstacle routing, counting optimal nonadjacent selections, directed Euler trails, and counting shortest paths. The overlap problem acts as a calibration control. Three tasks calibrate one-versus-three thresholds. Five held-out tasks measure the selected policies at all three depths. Each task has two public examples and 20–27 independent hidden tests. The hidden tests include explicit edge cases, deterministic random cases, and larger inputs designed to expose inefficient solutions. Tasks require a stand-alone function with no imports or classes and run in the macOS sandbox from Phase 4. Saved submissions were regraded after the syntax filter was updated to admit harmless module constants and bounded literal exponentiation.

Fixed solutions use identical prompts at one, two, and three passes. Recorded fixed generations use greedy decoding, low reasoning effort, a 2,048 generation-token cap, and 4,096 context tokens per slot. The early measurements ran fully on Metal. After macOS memory pressure interrupted inference, the remaining runs kept the first three layers' expert weights on CPU. The parallel slot count also changed from one to two for the later deeper runs. The weight file and generation cap stayed fixed. Placement and batching can affect numerics and latency, so use the work estimate for comparisons and treat the scores as evidence from this pilot. The separate larger-cap diagnostic reruns one capped one-pass task with the available context budget. The retry also uses CPU expert placement and is excluded from accuracy and policy replay.

## Policies and cost accounting

| Policy | Signal and action |
| --- | --- |
| Prompt-length router | Choose one or three passes using the tokenizer length. Fit the threshold on the three calibration tasks. |
| Model forecast | Ask the one-pass model for a single depth digit with minimal effort. Run the selected depth on the original task. Use three if the forecast is missing. |
| Constrained model forecast | Prefill the visible-answer marker and restrict the one-pass response to a single digit using a grammar. Run the selected depth on the original task. |
| Generation-length retry | Start at one pass. Retry from scratch at three if it truncates or crosses a threshold fit on calibration. |
| Public-test retry | Start at one pass. Retry the original task at three if the first response fails a public check or is incomplete. |
| Public-test retry from two | Start at two passes. Apply the same retry rule to choose whether to run three. Added as an exploratory comparison after the one-pass arm hit the cap on all held-out tasks. |
| Public-test ladder | Use the same public checks between one, two, and three passes. |
| Public-feedback repair | When one pass fails a public check, give its candidate and failing public examples to a three-pass repair call. If there is no candidate to repair, retry the original prompt. |

Each calibration rule maximizes calibration solves and then minimizes estimated work. Both are simple baselines given three calibration problems. The forecast and repair are separate measured model calls. All policy choices are replays across measured calls and exclude hidden answers when routing. Replays charge for every attempted generation, including the forecast and all rejected submissions, and include public grading time for checks used to route. Hidden grading time and model startup are excluded. The work estimate is `(12 + 12 × passes) × (prompt + generated tokens)` per request.

Fixed one, two, and three are the direct comparisons. For a given policy work budget, the random baseline presents the best expected accuracy from a depth-independent mixture of the fixed alternatives with the same measured average work, if such a mixture exists. The oracle uses hidden labels to choose the cheapest correct fixed response per task. It represents an optimistic reference, and excludes the cost of finding that response.

## Measured coding results

The 30-call benchmark includes 21 fixed-depth submissions, eight minimal-effort forecasts, and one three-pass repair with a partial one-pass candidate. Five tasks form the held-out set, with 120 hidden checks across them. A task counts as solved when every check passes.

| Held-out problem | One pass | Two passes | Three passes |
| --- | --- | --- | --- |
| Lexicographic supersequence | Token cap | Token cap | Token cap |
| Obstacle-grid routing | Token cap | Token cap | 22/22 checks |
| Count optimal nonadjacent selections | Token cap | Invalid final format | Disallowed imports |
| Lexicographic directed trail | Token cap | Token cap | Token cap |
| Count shortest routes | Token cap | Token cap | 23/23 checks |

The shortest-route solution used a module-level constant. After the grader admitted that syntax and rescored the saved text, the solution passed every check. A three-pass repair on the same task also passed every check and used 302 fewer generated tokens than the three-pass run from scratch. With the partial candidate and public examples in the repair prompt, the total work was still about 4% lower for the second call on that task. The verifier missed a different failure on the calibration scheduling task. The one-pass candidate passed both public examples and only 16 of 23 hidden checks.

| Policy | Held-out solves | Estimated work relative to fixed three |
| --- | ---: | ---: |
| Fixed one | 0/5 | 59% |
| Fixed two | 0/5 | 79% |
| Fixed three | 2/5 | 100% |
| Prompt-length router | 0/5 | 59% |
| Model forecast | 2/5 | 109% |
| Constrained model forecast | 0/5 | 64% |
| Generation-length retry | 2/5 | 159% |
| Public-test retry | 2/5 | 159% |
| Public-test retry from two | 2/5 | 179% |
| Public-test ladder | 2/5 | 238% |
| Public-feedback repair | 2/5 | 158% |
| Cheapest-correct oracle | 2/5 | 66% |

Fixed three gave the best measured accuracy and was cheaper than every tried policy that matched it. All five one-pass submissions hit the cap, so a retry from one paid for a full shallow attempt on every task. The minimal-effort forecast returned two valid decisions on the held-out set, both choosing three. Its three missing decisions also fell back to three. The constrained forecast returned one valid token on each of the eight tasks and chose one pass every time. The oracle demonstrates room for a signal that can distinguish where another pass pays off. Its choices depend on hidden results.

The one-pass retry for counting optimal nonadjacent selections exhausted its expanded 3,881-token cap. The larger allocation still left that sample without a scored solution. This is one diagnostic case, with CPU expert placement enabled on the retry. [Budget and request controls](../results/inkling-request-depth-probe.json)

[Per-call results](../results/inkling-harder-coding-m5.json) · [Policy replay](../results/inkling-harder-coding-policies.json)

## What is established research?

- **Token-level early exit** has published precedent. CALM calibrates confidence-based layer exits in autoregressive generation. Huginn investigates recurrent depth and convergence between successive next-token distributions. Recent work on continuous depth batching also measures the scheduling and cache changes needed for token-level depth adaptation. [CALM](https://arxiv.org/abs/2207.07061) · [Huginn](https://arxiv.org/abs/2502.05171) · [Continuous Depth Batching](https://arxiv.org/abs/2608.09444)
- **Execution-guided coding** has published precedent, including tests for candidate selection and test-time refinement. This pilot uses supplied public checks and varies the solver's internal recurrence across attempts. [CodeT](https://arxiv.org/abs/2207.10397) · [S*](https://arxiv.org/abs/2502.14382)
- **Setting depth on full Inkling** is documented at initialization. At our pinned llama.cpp revision, the loader reads the pass count, sizes the cache slots, and later builds the computation graph around that count. Transformers documents a load-time override and vLLM exposes startup overrides for both loop count and optional shared attention KV. The convolution states remain separate in vLLM's shared-KV mode. [llama.cpp loader and graph](https://github.com/ggml-org/llama.cpp/blob/b12651/src/models/inkling2-loop.cpp) · [Transformers integration](https://huggingface.co/blog/inkling2mini) · [vLLM integration](https://vllm.ai/blog/2026-11-20-inkling2-mini)

## Single-model dynamic configuration probe

The [native follow-up](inkling-native-depth.md) now verifies request-local depth on the full IQ4_NL GGUF with a patched llama.cpp build.

The full GGUF server ignored three candidate request fields on the pinned build. In the five-hop control, plain one-pass generation and each attempted override returned identical token-ID traces of 148 generated tokens. A real three-pass startup produced a different 171-token trace. Both depths returned the correct node. The simpler arithmetic control produced the same trace even after the real startup override, so it was insufficient to distinguish depth. [Measured request controls](../results/inkling-request-depth-probe.json)

The pinned Transformers source reads loop count during forward and expands a fresh cache to cover the chosen depth. To check this, the CPU probe initializes the official Inkling implementation at a tiny test size with random weights. It changes between one, three, two, and one pass on the same model object, then compares prompt and decode logits to separately initialized references holding identical weights. All four requests match bit-for-bit, with 4, 8, 6, and 4 cache slots. The parameter objects stay identical throughout.

Changing the depth mid-request with the old cache had different behavior. Moving from one to three produced different logits from a request which had used three from the start. Moving from two to three produced an index error. The reusable-weight result supports a **serialized, request-level** approach with a fresh cache and depth fixed throughout each request. It is an architecture smoke test. Full-checkpoint throughput, concurrent depth switching, and per-token halting on the full checkpoint remain unmeasured. [Pinned Transformers source](https://github.com/huggingface/transformers/blob/d8f10a82213a3a9db48385aba3a4b57ab535de50/src/transformers/models/inkling2_loop/modular_inkling2_loop.py) · [CPU probe result](../results/inkling-transformers-depth-architecture.json)

For a full local implementation, first move depth from model-wide configuration to request-local state while sharing the immutable model weights. Build the decode graph and caches for that request's chosen depth and group requests at equal depth for batching. Validate token-level equivalence to the fixed-depth loader, including a revisit of one depth after switching away. This isolates serving mechanics from the choice of routing signal.

A native per-token experiment would need to define how deeper passes read the history of tokens that stopped early. Possible research designs include regenerating the missing cache state, using a deliberately shared history, or making a provisional prediction and verifying it. Inkling has both attention and convolution state to account for. Compare a candidate runtime against independently loaded fixed depths before timing it, and measure the cost of any prediction heads and cache repair. [CALM](https://arxiv.org/abs/2207.07061) · [Late Entry preprint](https://arxiv.org/abs/2611.24576)

## Reproduce

Follow the [pinned GGUF setup](inkling-feasibility.md#reproducing-the-corrected-protocol), set the paths to the server and model, and run from the repository root. The benchmark writes each completed answer, and rerunning with the same settings resumes the report.

```sh
python scripts/benchmark_inkling_coding.py \
  --server "$INKLING_LLAMA_SERVER" --model "$INKLING_RESEARCH_GGUF" \
  --output runs/inkling-harder-coding.json --logs runs/inkling-coding-logs --depths 1

python scripts/benchmark_inkling_coding.py \
  --server "$INKLING_LLAMA_SERVER" --model "$INKLING_RESEARCH_GGUF" \
  --output runs/inkling-harder-coding.json --logs runs/inkling-coding-logs --depths 3 2 --cpu-moe-layers 3 --parallel 2

python scripts/probe_inkling_request_depth.py \
  --server "$INKLING_LLAMA_SERVER" --model "$INKLING_RESEARCH_GGUF" \
  --coding-results runs/inkling-harder-coding.json \
  --output runs/inkling-request-depth.json --logs runs/inkling-coding-logs --cpu-moe-layers 3

python -m looplab.coding_policies --measured runs/inkling-harder-coding.json \
  --request-probe runs/inkling-request-depth.json --output runs/inkling-coding-policies.json
```

The separate architecture probe requires Transformers at the pinned revision and CPU PyTorch. It downloads no model weights.

```sh
python -m pip install 'transformers @ git+https://github.com/huggingface/transformers.git@d8f10a82213a3a9db48385aba3a4b57ab535de50'
python scripts/probe_inkling_transformers_depth.py --output runs/inkling-transformers-depth.json
```
