# LoopLab research plan

## What we want to learn

Use a single checkpoint to ask whether extra applications of a weight-shared block improve exact-match accuracy, where they help, and where the extra work hurts or stops paying off. Independently trained untied models test how this trade-off compares with conventional depth. Later experiments will test whether a controller can select depth on unseen inputs and whether representations change systematically across passes.

## Phase 1 design

The task is directed graph traversal. Each example presents a shuffled list of edges from a randomly labeled 12-node cycle, a start node, and a hop count in fixed-width binary. The classifier predicts the node reached after exactly that many hops. A symbolic solver can compose successors one at a time, so hops give a controlled measure of serial work at a fixed input length. Global attention could learn multi-hop shortcuts, so a forward pass has no prescribed correspondence to a graph hop.

The model is a small bidirectional encoder. All tokens represent data available at inference, and the target node is never appended to the sequence. Separate learned embeddings for the two roles in an edge and a learned absolute position embedding feed a pre-norm block with multi-head self-attention, a GELU MLP, and residual additions. In the looped model the same block transforms its own output repeatedly. The conventional baseline uses an independent block at each layer. A normalized readout at the final query token predicts the destination. Each completed pass or layer can expose a detached activation tensor for later analysis.

| Comparison | Controlled quantity | Expected difference |
| --- | --- | --- |
| Looped sweep | Exact checkpoint, examples, and readout | Number of repeated block applications |
| Parameter-matched untied | Exactly one stored block, same embeddings and head, same update count | Each example gets one block application |
| Effective-depth-matched untied | Same number of block applications as the maximum loop depth, same width, same update count | Independent layer parameters and higher cumulative training compute |
| Training-compute-matched untied | Same deep untied architecture, training forward-matmul budget matched to the actual mixed-depth schedule within one untied training step | Fewer optimizer updates and examples |

The two deep baselines also match the looped maximum in estimated inference forward FLOPs per item. Shallow and deep inference matches refer to the corresponding sweep points only. Report parameter counts, optimizer steps, examples seen, and estimated FLOPs together so that these matching criteria remain explicit.

Train a shared checkpoint by sampling one depth per batch, balanced across consecutive windows containing all trained depths. Take the supervised loss at the selected depth. Gradients flow through every application. This is a deliberate variable-depth training regime and can change the maximum-depth optimum. A later fixed-depth shared control will estimate that effect. Retaining activations for backpropagation means training memory can grow with depth even though the stored parameter count stays constant.

Graph identity is the ordered successor table, independent of edge order and query. Stable hashing assigns each labeled graph to train, validation, or test. Graphs appear once per generated corpus. Validation and in-range test each contain equal numbers of cases at every trained hop count. A separate test partition uses larger hop counts with the same graph size. Loop sweeps reuse the exact same evaluation cases. The fixed-length design isolates hops from length and does not address length extrapolation. The pilot uses hop values 1–4 for training and 5–6 for OOD. Both use the same trained binary digit tokens. OOD still changes the numerical pattern, and Phase 2 will add independent length and difficulty controls.

Use symbolic traversal to verify the labels and report the accuracy of uniform guessing over all nodes and over non-start nodes. Record in-range and OOD scores separately. For the first pilot, report exact counts from a fixed schedule and one seed. Before making research claims, run multiple independent seeds and paired uncertainty estimates. Use validation for architecture, hyperparameter, and controller decisions before evaluating final test data.

## Repository and data flow

| Path | Role |
| --- | --- |
| `src/looplab/model.py` | Shared and untied transformer models and activation capture |
| `src/looplab/graph.py` | Versioned data generation and graph-level split |
| `src/looplab/experiment.py` | Training, comparison arms, evaluation, and measured artifacts |
| `src/looplab/benchmarks.py` and `src/looplab/phase2.py` | Multi-task, multi-seed benchmarks and structured exports |
| `configs/` and `scripts/` | Reproducible smoke and pilot runs and Colab entry point |
| `tests/` and `.github/workflows/` | Structural checks, integration tests, and CPU CI |
| `results/` | Small measured result files for reproducibility and offline use |
| `src/looplab/snapshot.py`, `src/looplab/api.py`, and `frontend/` | LoopScope snapshot builder, optional read API, and offline dashboard |

Phase 2 writes versioned JSON, per-example Parquet predictions keyed by trained instance, split, sample ID, and depth, and optional query activation vectors. LoopScope uses React, TypeScript, Vite, Tailwind, and Recharts. Its static snapshot shares data with the read-only FastAPI endpoints so the browser can display measured results without a model or GPU. Every displayed dataset carries its provenance. [Phase 2 protocol and artifact schema](phase2-benchmarks.md)

## Milestones and acceptance criteria

| Phase | Deliverable | Acceptance criteria |
| --- | --- | --- |
| 1. Transformer and pilot | Train both model families on one controlled task | Tests verify parameter sharing, independent untied weights, tensor shapes, gradient flow, loop semantics, graph splits and labels, cost matching, and an end-to-end run. Produce a measured local pilot with an in-range and OOD loop sweep. |
| 2. Benchmarks | Add reachability, arithmetic chains, and algorithmic sequences | Run paired sweeps across seeds and difficulty levels. Include shortcut controls, fixed-depth shared training, longer inputs, synchronized latency, supported peak memory, uncertainty, and versioned JSON/Parquet. Document where additional loops help or hurt. |
| 3. LoopScope | Build a GPU-free web viewer backed by recorded runs | A user can filter models and tasks, compare depth and compute, inspect individual cases, and explore a PCA fit shared across the compared activation snapshots. Illustrations, if included, carry a visible label. Report explained variance and avoid inferring a mechanism from a projection. |
| 4. ThinkBudget | Fit a lightweight input-based depth policy | Use disjoint controller-training and calibration data, then lock the policy before held-out testing. Compare fixed min/max, seeded random, adaptive, and a hindsight oracle. Include same-mean-compute controls, controller overhead, and measured batch/individual latency. |
| 5. Inkling research | Optional verified runtime and adapter | Pin a checkpoint and runtime, smoke-test actual pass counts 1/2/3, record cache policy and memory, and show reproducible inference. Only then add an adapter and benchmark matched prompts with fixed sampling settings. See [feasibility](inkling-feasibility.md). |

## Risks that affect interpretation

- Full attention can access every edge immediately. The benchmark measures learned accuracy under more computation without enforcing a pointer-following algorithm.
- The graph family has a fixed number of nodes, one outgoing edge per node, and no unreachable targets. The pilot cannot establish general graph reasoning.
- A run with one seed can guide debugging. The independent seed replicates needed for a research result come in Phase 2.
- The forward FLOP estimate counts dense matrix multiplications and is a budgeting proxy. Backpropagation, normalization, activation functions, memory traffic, optimizer overhead, and backend behavior are outside the estimate.
- A later controller must pay for feature extraction and any probe passes. A hindsight oracle can examine correctness at all depths, so its reported cost counts the selected depth and serves only as a reference.
