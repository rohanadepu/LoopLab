# LoopLab showcase verification

The production showcase runs from local static files. It reads the archived Phase 2 snapshot and recorded Inkling results. No new experiment inference was run.

## Preview locally

From the repository root, use Node 24 and npm.

```sh
cd frontend
npm ci
npm run build
npm run preview -- --host 127.0.0.1 --port 4173 --strictPort
```

Open [the research showcase](../#overview). Open [the depth and compute dashboard](../#benchmarks) to start with the original benchmark controls. The original case, activation, policy, and methodology hashes remain available.

## Build and automated tests

| Check | Result |
| --- | --- |
| `npm run build` | Passed TypeScript checking and the Vite production build |
| `npm test` | 6 tests passed, covering snapshot data and final-study evidence |
| Targeted repository tests | 27 tests passed, covering the dashboard snapshot, API, task labels, recorded-policy analysis, and coding grader |
| Local evidence links | Every research report and its local measurement links resolved in the build |

The targeted repository command uses the project’s Python environment.

```sh
python -m pytest tests/test_dashboard.py tests/test_completed_depth.py \
  tests/test_learned_depth.py tests/test_mixed_depth.py \
  tests/test_coding_policies.py tests/test_inkling_phase4.py
```

## Browser checks

The built showcase was exercised in Chrome at 1440 × 1000, 390 × 844, and 320 × 740. The checks covered the research anchors, shared and untied diagrams, keyboard skip link, manual steps with reduced motion, play and pause, the recorded 3 → 5 → 2 answer replay, and selection of the fixed, routed, and hindsight results. The browser also exercised benchmark, model, split, depth, comparison, and profile selectors, case selection and search, individual PCA trajectories, validation policy replay, and snapshot metadata. All tested views fit the viewport. The test blocked requests outside localhost and observed no external asset requests, failed resource loads, or browser exceptions.

The diagrams are explanatory. The case replay, policy chart, and benchmark tools use repository measurements. See the [research summary](research-showcase.md) and the [completed-depth report](inkling-completed-depth.md) for the evidence and interpretation.
