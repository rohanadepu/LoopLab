# Inkling research checkpoint feasibility

Reviewed 2026-11-23. The 24 GB Apple M5 ran the research IQ4_NL GGUF with llama.cpp and Metal at a 512-token context. Memory pressure interrupted the first launch. The successful retry used explicit full GPU offload and skipped automatic fitting.

The [Phase 4 follow-up](inkling-phase4.md) uses one larger slot and adds arithmetic, execution-tested Python, and adaptive-depth replay.

## Checkpoints and loop controls

- **Inkling 2 Mini** has 26.4B stored parameters in a multimodal mixture-of-experts model. It runs six prelude and six coda layers once, with three visits to the middle twelve layers, for 48 layer applications per token. Earlier passes provide gated messages to the next pass. Thinking Machines Lab supports the standard model on Macs with at least 32 GB via Ollama at launch. [Release](https://thinkingmachines.ai/news/inkling-2-mini/) · [Model card](https://thinkingmachines.ai/model-card/inkling-2-mini/)
- **TML-d24-varloop-research** is a separate Apache-2.0 checkpoint. The card also links the publisher's acceptable use policy. It shares early training with the standard model, then samples one through five passes during later midtraining in a 1:2:6:2:1 ratio and post-trains at three. Treat comparisons at different loop counts as within-checkpoint interventions. Later training also differs between the two checkpoints. [Research model card and terms](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)
- **Transformers** documents `text_config={"loop_num_passes": N}` at load time. The vLLM integration exposes a startup override with `text_config.loop_num_passes` and a separate cache-sharing option. Keep cache behavior fixed within a sweep. The chat template's `reasoning_effort` changes prompting and must also be held fixed. [Transformers release integration](https://huggingface.co/blog/inkling2mini) · [vLLM implementation notes](https://vllm.ai/blog/2026-11-20-inkling2-mini)
- **llama.cpp** documents a startup override for the ggml-org research GGUF. The default is three passes, and the documented range for this build is 1–6. Each pass has its own KV and convolution caches. Plan one server launch per depth. Ollama's corresponding variable-pass control remains unverified. [Research GGUF card](https://huggingface.co/ggml-org/TML-d24-varloop-research-GGUF?local-app=ollama)

## Memory and runtime candidates

| Route | Evidence | Implication |
| --- | --- | --- |
| Standard Mini on 24 GB Mac | ggml-org IQ4_NL is 17.6 GB. Unsloth lists 13.63 GB UD-Q3_K_XL and 11.66 GB UD-IQ3_XXS for the fixed-loop model. | The smaller quants are candidates for a short, text-only local trial. Vendor launch support starts at 32 GB and smaller quants can change accuracy. |
| Research GGUF on 24 GB Mac | IQ4_NL is 17.6 GB (about 16.4 GiB). Q8_0 is 27.8 GB and BF16 is 52.2 GB. | The IQ4_NL trial ran at a 512-token context. Both higher-precision files exceed installed memory. At IQ4_NL, macOS, Metal buffers, and pass-specific caches compete for remaining memory. |
| Native research checkpoint | Model repository is 20.2 GB, including a 19.5 GB main shard. The native release mixes NVFP4 and MXFP8. vLLM documents support on Blackwell, Hopper, and DGX Spark. | Disk size is insufficient to predict resident memory or native-kernel support. Native MPS inference remains unverified. |
| Free GPU notebooks | Colab accelerator availability varies. Kaggle's T4x2 offers 16 GB on each GPU. | A single T4 lacks enough VRAM for the full IQ4_NL weights. A split or CPU-offloaded GGUF run needs a separate trial. Treat the GTX 1060 as a CPU fallback machine for Phase 1 and exclude it as a full-offload research target. |
| NDIF | NNsight documents free remote access to the research model with the hosted deployment's configured pass count. | Useful for optional white-box inspection. Availability of per-depth hosted inference for a sweep remains unverified. |

[Standard GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF?local-app=vllm) · [Unsloth quant sizes and quality](https://unsloth.ai/docs/models/inkling-2-mini) · [Native research files](https://huggingface.co/thinkingmachines/TML-d24-varloop-research/tree/main) · [Colab resource limits](https://research.google.com/colaboratory/faq.html) · [Kaggle accelerator notice](https://www.kaggle.com/product-announcements/735239) · [NNsight guide](https://nnsight.net/blog/2026/11/20/opening-the-box-of-inkling-2-mini-using-nnsight-ndif/)

## Measured M5 pilot

The research GGUF answered the same 48 held-out graph problems at each depth, eight per hop count. The server logs verified the expected number of layer applications. The two numbers in each accuracy cell are correct answers and cases tested.

| Passes | Layer applications | Hops 1–4 | Hops 5–6 | Total | Median answer | Peak sampled RSS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 24 | 3/32 | 0/16 | 3/48 | 0.49 s | 8.77 GiB |
| 2 | 36 | 3/32 | 0/16 | 3/48 | 0.64 s | 14.90 GiB |
| 3 | 48 | 4/32 | 1/16 | 5/48 | 0.87 s | 15.62 GiB |
| 4 | 60 | 3/32 | 0/16 | 3/48 | 1.79 s | 11.76 GiB |

Uniform guessing from the twelve allowed letters would average four correct answers. The three-pass model had the highest measured score, with two additional correct predictions over the other settings. The saved LoopLab classifier got 8/48 at both three and four loops on the same graphs. It trained on this task family and reads structured graph tokens, while Inkling received zero-shot text prompts. This small pilot measures constrained direct answers with thinking effort set to zero.

Observed system swap increased by as much as 3.19 GiB above the start of a successful pass-count run. RSS and startup time varied with file residency and system load. The observed completion latencies are descriptive for this sweep. The trial establishes local short-context inference on this machine under the tested settings. [Per-case answers and telemetry](../results/inkling-research-m5-pilot.json)

### Answer protocol correction

At two and four passes, the original one-letter protocol returned the starting node on 38 of 48 graphs. Every target differs from the start. A three-pass follow-up reproduced all 18 original predictions in a matched subset and missed three easy sanity checks. Unconstrained direct-answer and written-path requests returned empty visible answers and reached their token caps on all 18 cases in each condition.

A response-channel probe identified thinking output before the visible answer, even with effort set to `none`. Both probed controls used all 24 allowed tokens without a final answer. Low effort with an 80-token cap produced the correct final answer for both controls, including a one-hop graph. That change combined a different effort setting with a larger cap, so the relative effects of those settings remain open. [Diagnostic observations](../results/inkling-prompt-diagnostic.json) · [llama.cpp server interface](https://github.com/ggml-org/llama.cpp/blob/b12651/tools/server/README.md)

Treat the original accuracy sweep as a diagnostic of that answer protocol. Before scoring a new sweep, check direct answers and short paths at three passes on fresh validation graphs. Allow the model to finish its thinking, score the parsed final answer, and record truncations, formatting failures, generated tokens, and latency. Freeze one validated prompt and generation budget before running paired comparisons at different loop counts on untouched cases.

## Corrected held-out sweep

The pinned IQ4_NL checkpoint answered the same 180 fresh graphs at each depth, with 30 cases per hop count. The prompt, low thinking effort, and 192-token generation cap were fixed after three-pass validation. Accuracy counts a token-cap stop as a miss. Median request time includes concurrent scheduling.

| Passes | Correct | Correct by hop, 1–6 | Truncated | Median generated tokens | Median request | Slots |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 168/180 (93.3%) | 30, 30, 30, 30, 26, 22 | 12 | 132.5 | 17.65 s | 8 |
| 2 | 171/180 (95.0%) | 30, 30, 30, 30, 28, 23 | 9 | 131 | 30.80 s | 8 |
| 3 | 179/180 (99.4%) | 30, 30, 30, 30, 30, 29 | 1 | 119 | 37.37 s | 8 |
| 4 | 178/180 (98.9%) | 30, 30, 30, 30, 30, 28 | 2 | 120 | 21.71 s | 4 |

All 120 one- through four-hop cases succeeded at every depth. Every miss across all four depths reached the generation cap. On five- and six-hop cases, one pass scored 48/60 and three passes scored 59/60. The paired three-versus-one increase across all 180 cases was 6.1 percentage points, with a 95% paired bootstrap interval of 2.8 to 10.0 points. Four versus three passes was −0.6 points, with an interval of −2.2 to 1.1 points. Bootstrap resampling drew matched cases with replacement within each hop count for 20,000 replicates.

Three passes had the highest observed accuracy and generated fewer tokens at the median than one or two passes. Its total timed run took 853.4 seconds versus 415.9 seconds at one pass, both with eight slots. Four passes took 971.5 seconds with four slots. The different concurrency changes both throughput and individual request latency. For a concurrency-independent cost proxy, multiply prompt plus completion tokens by the verified effective layer count. The proxy totals were 1.03M, 1.49M, 1.90M, and 2.37M layer-token applications at one through four passes. This count abstracts away expert routing, attention cost, and runtime effects.

The saved LoopLab classifier matched at most 29/180 on these identical graphs. LoopLab used learned structured-input classification, while Inkling used text generation with a separate token budget. The results describe one quantization, one synthetic graph family, and one generation budget. The depth effect measures how often Inkling reaches a correct answer within that budget.

[Per-case results, passes 1–3](../results/inkling-corrected-m5-sweep.json) · [Per-case results, pass 4](../results/inkling-corrected-m5-four-pass.json)

## Reproducing the corrected protocol

Use llama.cpp build **b12651** (commit `f5e6915c2`) and the 17.6 GB IQ4_NL file from the pinned ggml-org research revision. The script checks the model SHA-256 and verifies the effective layer count from the server log. Run it from the repository root after installing LoopLab. [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12651) · [Pinned IQ4_NL file](https://huggingface.co/ggml-org/TML-d24-varloop-research-GGUF/blob/7af7f5e17b57395455bd8a37d8cfefa98824ca6e/TML-d24-varloop-research-IQ4_NL.gguf)

```sh
python scripts/benchmark_inkling.py \
  --server /path/to/llama-server --model /path/to/TML-d24-varloop-research-IQ4_NL.gguf \
  --gpu-layers all --validation --passes 3 --per-hop 3 \
  --parallel 8 --case-seed 20261123 --reasoning-effort low --max-tokens 192 \
  --output runs/inkling-validation.json

python scripts/benchmark_inkling.py \
  --server /path/to/llama-server --model /path/to/TML-d24-varloop-research-IQ4_NL.gguf \
  --gpu-layers all --passes 1 2 3 --per-hop 30 \
  --parallel 8 --case-seed 20261123 --reasoning-effort low --max-tokens 192 \
  --output runs/inkling-passes-1-3.json --resume

python scripts/benchmark_inkling.py \
  --server /path/to/llama-server --model /path/to/TML-d24-varloop-research-IQ4_NL.gguf \
  --gpu-layers all --passes 4 --per-hop 30 \
  --parallel 4 --case-seed 20261123 --reasoning-effort low --max-tokens 192 \
  --output runs/inkling-four-pass.json --resume
```

The adapter starts a loopback server process per depth, with 512 context tokens per slot. It uses greedy decoding with prompt reuse disabled and parses the model's completed visible final answer. Empty and malformed answers have separate status counts, and a response at the token cap remains a scored failure even when it contains a letter. Before the timed cases, each process runs the same three inexpensive sanity checks. The JSON contains final answers, response status, end-to-end request latency, server-reported generated tokens, prefill and decode timings, sampled peak RSS, and macOS system swap. Request latency includes the effects of concurrent scheduling. Total sweep time per depth measures elapsed time across the timed cases. Add `--looplab-checkpoint runs/weights/looped.pt` to evaluate the saved Phase 1 model on CPU on the identical graphs.

The three-pass validation completed all three sanity checks and solved all 18 fresh graphs, with zero truncations. This run selected the low-effort, 192-token settings before the held-out comparison. The comparison uses 30 cases per hop across hops 1–6 and excludes graph IDs used in the previous Phase 1 holdout. Validation and test assignments are disjoint by graph hash. [Measured validation](../results/inkling-corrected-validation.json)

The eight-slot four-pass attempt hit a Metal compute error, and a later eight-slot retry reached the swap guard during loading. Four passes ran with four slots at the same context size per request, prompt, sampling settings, and generation cap. The slot count matters when interpreting latency.

[llama.cpp Inkling integration](https://github.com/ggml-org/llama.cpp/pull/32694) · [llama.cpp Metal build notes](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) · [Research GGUF startup override](https://huggingface.co/ggml-org/TML-d24-varloop-research-GGUF?local-app=ollama)
