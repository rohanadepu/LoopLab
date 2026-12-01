# Per-request Inkling depth with one GGUF load

The native prototype adds a context-local pass count to llama.cpp b12651 at commit `f5e6915c28f10330885fcb9243a93ae98d3115ab`. It runs the full IQ4_NL `TML-d24-varloop-research` GGUF on the 24 GB MacBook Air M5. One process loads the weights at depth three and accepts sequential requests at depths one, two, and three. [Upstream Inkling graph](https://github.com/ggml-org/llama.cpp/blob/b12651/src/models/inkling2-loop.cpp)

## How the patch works

1. Model loading uses the chosen maximum depth to prepare the layer mappings. Recurrent graph slots refer to the same physical weights.
2. Each request constructs a new `llama_context` and provides its chosen `inkling2_loop_passes`. A value of zero keeps the loaded default. A positive value requires the variable-loop architecture and can be up to the loaded capacity.
3. The graph uses the context's depth. Both attention KV and convolution state allocation use only the slots visited at that depth. Each request releases its context after generation.
4. The executable keeps the model alive across requests. A rejected request leaves it available for the next request.

The prototype is serial. Depth is constant for the lifetime of each request context. The C struct layout changes, so compile the driver and library together from the patched checkout.

## Measured result

The shared process loaded **one 17.6 GB set of tensor weights** and handled the depth sequence `3, 1, 2, 3, 4, 1, 2, 3, 1`. All eight valid requests matched fixed-depth references over **192 generated token positions**. At each position, the greedy token ID and the fingerprint of the entire float32 logit vector matched. Separate processes loaded each reference at its exact depth and used the default context path in the same patched build. The four-pass request was rejected, and later requests still matched. At least one same-prompt fixed one-versus-three control produced different logits, confirming that the comparison could detect a depth change.

| Request depth | Effective layer visits per token | KV and recurrent buffers per request |
| ---: | ---: | ---: |
| 1 | 24 | 49.8 MiB |
| 2 | 36 | 74.7 MiB |
| 3 | 48 | 99.7 MiB |

These figures use 512 context tokens and keep the first three layers' expert weights on CPU. They track cache allocation, with temporary compute buffers separate. The shared model loaded once in 14.9 seconds. Fresh contexts took about 21–150 ms to initialize before prompt processing. The separately loaded references took 3.3–6.2 seconds each to load, with warmer file cache conditions. The two prompts were a graph question and a Python problem. This validation measured the first 24 generated tokens per request and checked serving equivalence. [Measurements and token checks](../results/inkling-native-depth-m5.json)

## Reproduce on macOS

Install CMake and the macOS Command Line Tools. Use a dedicated upstream checkout because the build script applies a patch to it. Start at the LoopLab repository root.

```sh
git clone --depth 1 --branch b12651 https://github.com/ggml-org/llama.cpp.git runs/llama.cpp-b12651
scripts/build_inkling_native_depth.sh runs/llama.cpp-b12651 runs/inkling-native-build

python scripts/benchmark_inkling_native_depth.py \
  --binary runs/inkling-native-build/inkling-depth \
  --model "$INKLING_RESEARCH_GGUF" \
  --output runs/inkling-native-depth.json --logs runs/inkling-native-logs
```

Set `INKLING_RESEARCH_GGUF` to the pinned local IQ4_NL model described in the [checkpoint setup](inkling-feasibility.md#reproducing-the-corrected-protocol). The benchmark checks the file hash and saves each completed comparison arm, so it can resume with the same binary and settings.

The executable takes a model path, loaded pass capacity, number of CPU expert layers, and context size. It prints a ready record and accepts one line per request containing the chosen depth, token limit, and hex-encoded UTF-8 prompt separated by tabs. Each response is a JSON line with a token trace or a request error. For example, this sequence uses one model load.

```sh
python -c 'p = "Continue the sequence 1, 2, 3,".encode().hex(); print(*[f"{d}\t8\t{p}" for d in (1, 3, 2)], sep="\n")' \
  | runs/inkling-native-build/inkling-depth "$INKLING_RESEARCH_GGUF" 3 3 512
```

A caller can now supply a depth choice without waiting for the model to reload. Policy quality remains a separate measurement. The earlier [harder coding pilot](inkling-coding-depth.md) gives fixed-depth and routing baselines for measuring it.
