# NEMO-IVF Code Guide

## 1. Main execution paths

### End-to-end algorithm

`scripts/query_driven_ivf.py`

Actions:

```text
init, train, organize, export, evaluate, state, smoke,
run, public, summary, external
```

Important functions:

- `ensure_navigation`: Raw/NQ/NC/NQC initialization, training, and build routes.
- `ensure_state`: Raw or single-round organization, manifest generation, and validation.
- `run_multi_step`: analysis-only R2/R3 state transitions.
- `run_dataset`: frozen matrix execution.
- `run_public`: post-freeze public confirmation.
- `main`: dataset/device dispatch.

### Engineering evaluation

`scripts/query_driven_ivf_engineering.py`

Provides frozen-state conversion, backend timing, reference/optimized A/B evaluation, full-label equivalence checks, external baselines, and result aggregation. It does not change the algorithm.

### WebVid entry

`scripts/query_driven_ivf_webvid.py`

Uses the same core implementation to run N0+O0, NQC+O0, and NQC+OMC R1 on the official WebVid 10K protocol, then evaluates CORAL and summarizes equal-Recall comparisons.

### Raw IVF and exact GT

- `scripts/prepare_jointivf.py`: CPU or native GPU KMeans and Raw assignments.
- `scripts/compute_gt.py`: resumable exact top-k GT generation.
- `scripts/evaluate_ltr_router.py`: route generation and timing for Raw and NQC models.
- `scripts/evaluate_parametric_router.py`: shared route-generation utility.
- `scripts/query_driven_ivf_loop.py`: index export, subprocess logging, CSV I/O, and legacy support.

## 2. Core Python modules

| Module | Responsibility |
|---|---|
| `navigation_pipeline.py` | NQ/NC/NQC training, final checkpoints, build routes |
| `query_driven_ivf.py` | Raw+D router, metric-aware scoring, membership targets/losses |
| `parametric_router.py` | Projection and linearized cell-scoring implementation |
| `organization_pipeline.py` | Shared demand data, budgets, statistics, Stage A/B, materialization |
| `query_demand_membership.py` | Candidate combos, unique coverage/cost evaluation, deterministic selection |
| `query_reassignment.py` | Assignment utilities, route membership, inverted lists |
| `evaluation_pipeline.py` | Route/exact curves, anchors, Recall–QPS comparison |
| `compact_ivf.py` | Versioned CSR NPZ/BIN, validation, streaming legacy conversion |
| `external_baseline.py` | Optional official CORAL evaluation with existing indexes |
| `ground_truth.py` | Exact top-k computation and resumable output |
| `entry_router.py`, `fbin.py` | Binary formats, hashes, file utilities |
| `routing_diagnostics.py` | Scan statistics and coverage diagnostics |

Several scripts named for earlier experiments remain because core modules import their support functions. They are not separate algorithms or recommended alternative pipelines.

## 3. State and artifact pairing

Every learned state should pair:

```text
state.json
model.pt (unless Raw)
routing_centroids.npy
build_routes.bin
ivf.npz or ivf.csr.npz
organization.json (for OMC)
evaluation/validation_metrics.json
```

Manifests record model, routes, routing-centroid, and index SHA256 values, plus parent state for multi-round analysis. Do not infer state relationships from directory names alone.

CSR cache keys additionally bind state ID, format version, source index hash, model/routes hashes, metric, and generated binary hashes. “File exists” is not a sufficient cache hit condition.

## 4. C++ tools

### `cpp/gpu_kmeans_ivf.cpp`

Uses `faiss::Clustering` with `faiss::gpu::GpuIndexFlatL2`:

- reads a sample fbin and validates dimensions and finite FP32 values;
- performs native Lloyd iterations with GPU nearest-neighbor search;
- writes raw centroids and a report containing per-iteration objective, search time, imbalance, nsplit, total time, and memory information.

Python converts these centroids to the existing Raw IVF cache format.

### `cpp/test_joint_ivf_pipeline.cpp`

Standalone preassigned exact evaluator:

- reads dense legacy BIN or versioned CSR BIN;
- builds FAISS IVFFlat and clones it to GPU;
- preserves original vector codes and cell order;
- supports raw L2/IP, preassigned coarse IDs/distances, `overfetch=2`, and stable deduplication;
- writes Recall–QPS CSV, optional backend timers, and optional full labels for equivalence checks.

Build both through the repository’s standalone `cpp/CMakeLists.txt`; no CORAL source checkout is required. A GPU-enabled FAISS library is still required even if the evaluator’s `--cpu` option is used, because GPU FAISS types are linked.

### Official RoarGraph and CDMG+ baselines

`prepare_ood_baselines.py` validates dataset/query/GT shapes and hashes, creates official GT containers, and builds a small fixture. `evaluate_ood_baselines.py` builds native indexes, runs official CPU searches, writes per-L labels, and independently recomputes Recall@100. `summarize_ood_comparison.py` merges these results with existing frozen NEMO-IVF and CORAL curves.

Typical commands are:

```bash
python scripts/prepare_ood_baselines.py preflight --dataset all --device cuda:5
python scripts/evaluate_ood_baselines.py build --dataset t2i1m --method roargraph
python scripts/evaluate_ood_baselines.py build --dataset t2i1m --method cdmg --device cuda:5
python scripts/evaluate_ood_baselines.py search --dataset t2i1m --method roargraph --repeat 1
python scripts/evaluate_ood_baselines.py summary --dataset t2i1m --method roargraph --repeats 1
python scripts/summarize_ood_comparison.py --dataset t2i1m
```

RoarGraph evaluation GT contains all IDs followed by all distances; CDMG search GT is ID-only. The two paths therefore share IDs but not container layout. T2I graph results are explicitly labeled L2 adaptations. WebVid baselines use the verified 1M training subset, not the official 2.5M-query prebuilt graph. See `docs/design-docs/active/2026-12-30-ood-anns-baselines.md` for the frozen protocol.

## 5. Configuration

`configs/query_driven_ivf/datasets.json` contains:

- root/base shapes and splits;
- GT and Raw IVF hashes;
- metric and `normalize=false`;
- temperature and steps per epoch;
- nprobe grids and Recall anchors;
- exact batch overrides for GPU memory safety.

`configs/query_driven_ivf/execution_plan.json` documents the frozen work matrix and reuse rules. It is a protocol artifact, not a second algorithm implementation.

`configs/query_driven_ivf/webvid.json` defines the WebVid protocol: 1M build queries, official 10K evaluation queries, top-100 IDs from official top-500 GT, raw-IP, and `nlist=10000`.

Absolute dataset paths in these files are examples from the original environment. Edit them before running elsewhere.

## 6. Environment variables

| Variable | Meaning |
|---|---|
| `NEMO_IVF_BINARY` | Override exact IVF evaluator path |
| `GPU_KMEANS_BINARY` | Override native GPU KMeans path |
| `CORAL_ROOT` | Optional external CORAL checkout for baseline evaluation |
| `ROARGRAPH_ROOT` | Official RoarGraph checkout used for native build/search |
| `CDMG_ROOT` | Official CDMG checkout used for fusion, native build, and search |
| `OOD_BASELINE_INDEX_ROOT` | Output root for baseline manifests, indexes, and result curves |
| `PYTHONPATH` | Must include `src` and repository root when running scripts directly |

## 7. Testing and validation

Run:

```bash
python -m pip install -e '.[test]'
pytest
cmake -S cpp -B cpp/build \
  -DFAISS_INCLUDE_DIR=/path/to/faiss \
  -DFAISS_LIBRARY=/path/to/libfaiss.so
cmake --build cpp/build --parallel
```

Core checks include metric-aware routing, membership candidate legality, unique coverage and budgets, CSR order preservation, round-trip compatibility, exact-GT helpers, and binary I/O.

Engineering validation additionally requires:

- identical final deduplicated IDs at every compared nprobe;
- identical Recall@10/100 and scan statistics;
- identical frozen routes when evaluating the same model;
- separate storage/startup, implementation, algorithm, and offline-build costs.

## 8. Files intentionally excluded

The repository does not include datasets, PATs, checkpoints, generated indexes, run logs, historical one-off analyses, or large experiment artifacts. It also excludes the full CORAL graph repository; `external_baseline.py` is optional and only invokes an externally installed official binary with existing indexes.
