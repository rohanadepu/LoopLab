# LoopLab

[Open the live project](https://looplab-rohan-adepu.vercel.app/#overview)

**How much does another transformer pass buy?** LoopLab trains small transformers from scratch and measures how accuracy changes when the same weights are applied repeatedly. The synthetic benchmark suite runs on CPU or Apple Silicon with no API key or pretrained model download.

[Phase 2 benchmarks](docs/phase2-benchmarks.md) · [Research plan](docs/research-plan.md) · [Inkling feasibility](docs/inkling-feasibility.md) · [Inkling Phase 4 pilot](docs/inkling-phase4.md) · [Harder coding and adaptive depth](docs/inkling-coding-depth.md) · [Native per-request depth](docs/inkling-native-depth.md) · [Learned compute controller](docs/inkling-learned-controller.md) · [Learned routing vs. fixed settings](docs/inkling-mixed-depth.md) · [Depth and completed errors](docs/inkling-completed-depth.md)

## How it works

The first benchmark presents shuffled directed edges, a binary hop count, and a start node. The model predicts where the path ends. Each edge occupies one position with separate learned embeddings for its source and destination. Bidirectional attention can read the entire graph and query. The Phase 2 suite adds graph reachability, arithmetic chains, and sequence selection and uses fixed sinusoidal positions for its longer-input tests.

```mermaid
flowchart LR
    Input["Shuffled edges + hop count + start"] --> Embed["Role and position embeddings"]
    Embed --> Shared["Looped model: one shared block"]
    Shared -->|"Repeat on the updated state"| Shared
    Embed --> Stack["Untied baseline: independent blocks"]
    Shared --> Head["Normalize and classify at the query position"]
    Stack --> Head
```

A block first applies layer normalization and self-attention, adds that update to the hidden state, then applies another normalization and a feed-forward update. The looped model creates one block and calls it repeatedly on its updated state. The autograd graph includes every call, so the gradients contributed by all passes accumulate into one set of block weights. The untied model uses an independent parameter set at each layer. Both use the same input encoding and output head design.

Training selects one loop count for each batch and supervises the final prediction at that depth. At inference, the same checkpoint can be run at any positive loop count. Evaluation sweeps the trained depths on the same examples. Activation capture returns a detached `[batch, positions, width]` tensor after each pass or layer.

## Run it

Use Python 3.12 for the tested setup. If your Mac only has the system Python, install Python 3.12 before creating the environment. Run from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.15.0'
python -m pip install -e '.[dev]'

python -m pytest
looplab --config configs/smoke.toml --device cpu --output runs/smoke.json
looplab --config configs/pilot.toml --device mps --output runs/pilot.json \
  --checkpoints runs/weights
looplab-phase2 --config configs/phase2.toml --device mps --output runs/phase2-m5
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell. On Linux or Windows, install the CPU-only wheel first with `python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`, then install the project. Use `--device cpu` on both Windows machines. For a compatible Mac or CUDA environment, `--device auto` prefers MPS, then CUDA, then CPU.

On free Colab or Kaggle, open a checkout or uploaded copy of this directory. In a notebook cell, use `%cd` to enter the project and run the shell entry point. It uses the notebook's installed PyTorch when that version meets the package requirements.

```python
!bash scripts/run_colab.sh configs/pilot.toml runs/notebook.json
```

Use `--validation-only` with the Phase 1 `looplab` command during development. That mode generates training and validation graphs. For a final evaluation, rerun the frozen config with the flag omitted. Python, PyTorch version, source fingerprint, device, seed, step counts, and exact accuracy counts are recorded in the result. Cross-device training can give different results.

The multi-seed runner has its own lightweight CPU configuration at `configs/phase2-smoke.toml`. It exports per-case predictions and query activations to Parquet alongside a JSON summary. [Phase 2 protocol and commands](docs/phase2-benchmarks.md)

### Inspect a trained model

Run the pilot command with `--checkpoints runs/weights`, then load the shared model and choose the number of passes.

```python
import torch

from looplab.graph import GraphTask, generate_examples
from looplab.model import ModelConfig, TransformerClassifier

saved = torch.load("runs/weights/looped.pt", map_location="cpu", weights_only=True)
config = ModelConfig(**saved["model_config"])
model = TransformerClassifier(config, depth=saved["depth"], shared=saved["shared"])
model.load_state_dict(saved["weights"])
model.eval()

cases = generate_examples(
    GraphTask(config.num_classes), "validation", (1, 2), 2, seed=95
)
tokens = torch.tensor([case.tokens for case in cases])
with torch.inference_mode():
    output = model(tokens, loops=3, capture=True)
print(output.logits.argmax(dim=-1).tolist())
print([state.shape for state in output.states])
```

## Phase 1 results

One M5 MPS run used 16,384 training graphs, 1,024 held-out in-range test graphs, and 512 held-out longer-hop test graphs. Each row reports exact-match accuracy for that run. Uniform guessing among non-start nodes has expected accuracy of 9.1%.

| Model | Block applications | Parameters | Est. forward MFLOPs per example | Test, hops 1–4 | Test, hops 5–6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Looped | 1 | 37,388 | 1.19 | 12.1% | 7.6% |
| Looped | 2 | 37,388 | 2.38 | 16.5% | 10.0% |
| Looped | 3 | 37,388 | 3.57 | 24.4% | 0.0% |
| Looped | 4 | 37,388 | 4.75 | 23.7% | 0.0% |
| Untied, parameter matched | 1 | 37,388 | 1.19 | 12.5% | 8.6% |
| Untied, effective depth matched | 4 | 137,804 | 4.75 | 35.1% | 10.0% |
| Untied, training compute matched | 4 | 137,804 | 4.75 | 32.0% | 8.4% |

The shared checkpoint nearly doubled in-range accuracy from one to three passes. The fourth pass raised one-hop accuracy from 35.9% to 50.4%, while accuracy fell on three- and four-hop cases. The training-compute-matched untied baseline scored higher overall in range, driven by its 100% one-hop accuracy. It used 1,250 updates versus 2,000 for the shared model and matched the cumulative forward FLOP estimate within 0.02%.

The shared model got zero of 512 longer-hop cases correct at both three and four passes. In a follow-up check at three passes, all 512 predicted nodes were one to four steps from the start, within the range of hops seen in training. This describes the predictions and leaves open how the model computed them.

During development, the initial flat edge encoding stayed near chance. The paired edge encoding was checked in a validation-only run before the final evaluation on a fresh, graph-disjoint test set. Repeating the seed and configuration on MPS produced small changes in some validation counts. The pilot provides a measured starting point for multi-seed experiments.

See the [measured results JSON](results/phase1-m5-pilot.json) for exact counts by hop, split, and model. See the [research plan](docs/research-plan.md) for the comparison design and limits of the compute proxy.

## Phase 2 results

The multi-seed M5 run trained 60 models across four benchmarks. Increasing the shared model from one to four applications improved in-range arithmetic from 45.9% to 50.8% and reduced harder sequence-selection accuracy from 46.2% to 41.4%. Both graph models scored below their task-specific one-edge shortcuts on in-range cases. The measured exports contain 219,648 predictions and 576 query activation vectors for LoopScope. [Results and methodology](docs/phase2-benchmarks.md#measured-results-on-the-m5) · [Summary JSON](results/phase2-m5/summary.json)

## Research showcase and LoopScope

The React and TypeScript showcase opens at `#overview` with the research narrative, an interactive architecture diagram, a recorded Inkling case replay, and measured held-out policy comparisons. It includes browser-readable research reports and links to the original measurements. The [research summary](docs/research-showcase.md) follows the project from controlled classifiers to native request-level routing. The [build and test report](docs/showcase-verification.md) records local preview and browser verification.

The original LoopScope dashboard opens at `#benchmarks` and ships with a static snapshot of the measured Phase 2 run. Use it to compare models and depths, inspect cases and errors, explore PCA trajectories, and replay fixed and difficulty-dependent depth policies. The dashboard can serve from a local static server with no GPU, account, or runtime Internet access.

With Node 24, run from the repository root.

```sh
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

For a production build, run `npm run build` in `frontend/`, then serve `frontend/dist/` from the repository root.

```sh
python -m http.server 4173 --bind 127.0.0.1 --directory frontend/dist
```

The shipped snapshot lives in `frontend/public/data/`. To regenerate it from a compatible measured export, run the Python snapshot builder before rebuilding the frontend.

```sh
python -m looplab.snapshot --source results/phase2-m5 --output frontend/public/data
```

The optional FastAPI server exposes the same snapshot at `/api/data` and serves the built dashboard from `/` when `frontend/dist` exists. Install `.[dev,dashboard]` and run from the repository root.

```sh
python -m pip install -e '.[dev,dashboard]'
python -m uvicorn looplab.api:from_environment --factory --host 127.0.0.1 --port 8770
```

`frontend` uses local assets by default. Build with `VITE_DATA_BASE=/api/data` to read the snapshot through the same-origin FastAPI routes. Run `npm test` and `npm run build` from `frontend` and `python -m pytest` from the root. [Policy replay and follow-up experiments](docs/phase2-benchmarks.md#what-the-depth-replay-found)

## Scope and limitations

- Cycle traversal and reachability cover synthetic cycle families. The benchmark suite tests difficulty extrapolation and length extrapolation on separate splits.
- The dense forward FLOP estimate captures matmul work and excludes memory traffic, optimizer work, and other operations. It cannot stand in for observed latency or peak memory.
- Hidden-state snapshots are a starting point for visualization. Similarity and PCA can describe geometric patterns but cannot establish the algorithm the model learned.
- The [optional Inkling Phase 4 pilot](docs/inkling-phase4.md) compares fixed depth and two ThinkBudget policies against locally measured research-checkpoint responses. The tested GGUF backend sets the pass count at model load.

Released under the [MIT License](LICENSE). Inkling checkpoint terms are documented separately.
