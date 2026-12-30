# NEMO-IVF

**Navigation-Enhanced Membership Organization for Inverted File Search**

NEMO-IVF is a query-supervised IVF system that learns **where queries should navigate** and **where each base vector should be stored**, without changing the original vectors or the final retrieval metric. Its default algorithm is **NQC + OMC, single round (R1)**.

## Why NEMO-IVF?

Standard IVF fixes both centroid-based routing and single-home membership. NEMO-IVF instead uses historical build queries and their exact nearest neighbors to optimize two coupled but distinct parts of the system:

1. **NQC navigation**: a residual query projector and learned cell navigation offsets choose better lists.
2. **OMC organization**: deterministic, query-demand-driven membership reconstruction chooses one or two actual positions for each vector, with or without preserving its Raw home.

The original query and base vectors, final L2/raw-IP distance, ground truth, and exact ranking semantics remain unchanged.

See [Algorithm](docs/ALGORITHM.md), [Code Guide](docs/CODE_GUIDE.md), [Validation Results](docs/RESULTS.md), and [current OOD-ANNS baseline results](docs/design-docs/active/2026-12-30-ood-anns-baseline-results.md).

The evaluation toolkit also supports native RoarGraph and CDMG+ build/search adapters for T2I, LAION, and WebVid, with shared build-query/GT budgets, independent Recall@100 recomputation, NDC/QPS curves, and offline cost manifests. T2I graph results are labeled as L2 adaptations; CORAL-backend graph replay is not treated as an official baseline result. See the [OOD-ANNS comparison protocol](docs/design-docs/active/2026-12-30-ood-anns-baselines.md).

## Pipeline

```text
Raw IVF (C0, A0)
  → query-supervised NQC navigation learning
  → query-demand-driven OMC membership reconstruction
  → compact CSR export
  → preassigned original-vector exact search
```

Navigation uses

```text
P(q) = q + W2 GELU(W1 LN(q) + b1) + b2
C_nav = C0 + ΔC
```

OMC permits every base vector to occupy one or two distinct cells. Raw home may be deleted, retained, moved, or supplemented by one copy. Global unique-GT coverage, posting-scan budget, and copy budget are enforced during deterministic greedy reconstruction.

## Repository layout

```text
src/ood_anns/                 Navigation, organization, CSR, evaluation, external baselines
scripts/                      End-to-end entry points and support utilities
configs/query_driven_ivf/    Frozen dataset and execution configurations
cpp/                          Standalone FAISS GPU KMeans and exact IVF evaluator
tests/                        Unit and regression tests
docs/                         Algorithm, code guide, and validation reports
```

## Installation

Python 3.10+ is required.

```bash
git clone https://github.com/misaka0714/nemo-ivf.git
cd nemo-ivf
python -m pip install -e '.[test]'
pytest
```

Core Python dependencies are NumPy, PyTorch, h5py, FAISS Python, and matplotlib. The C++ tools require CMake, CUDA, Boost.Program_options, OpenMP, and a **GPU-enabled FAISS build**.

## Build the C++ tools

```bash
cmake -S cpp -B cpp/build \
  -DFAISS_INCLUDE_DIR=/path/to/faiss \
  -DFAISS_LIBRARY=/path/to/libfaiss.so
cmake --build cpp/build --parallel
```

This produces:

- `cpp/build/gpu_kmeans_ivf`: native FAISS `Clustering + GpuIndexFlatL2` KMeans;
- `cpp/build/test_joint_ivf_pipeline_opt`: preassigned FP32 L2/IP exact IVF evaluation with CSR support and stable deduplication.

The C++ files do not require the CORAL graph implementation. Only optional CORAL baseline evaluation needs an external CORAL checkout and existing indexes, configured with `CORAL_ROOT`.

## Quick start

### 1. Prepare data

Expected per-dataset inputs are:

```text
base.fbin
query.train.fbin
query.train.gt.bin
query.val.fbin
query.val.gt.bin
```

`query.*.gt.bin` contains the original-metric top-100 exact neighbors as `int32[queries, 100]` with an 8-byte `(rows, columns)` header. To compute it:

```bash
python scripts/compute_gt.py \
  --base /path/to/base.fbin \
  --query /path/to/query.train.fbin \
  --output-prefix /path/to/query.train.gt \
  --metric ip --k 100 --batch-size 512 --device cuda:0
```

Edit `configs/query_driven_ivf/datasets.json` or `webvid.json` to point to your data and Raw IVF.

### 2. Build Raw IVF

CPU KMeans:

```bash
python scripts/prepare_jointivf.py \
  --data /path/to/dataset --nlist 10000 \
  --train-sample 640000 --kmeans-iterations 25 \
  --device cuda:0 --metric ip --kmeans-backend cpu
```

Native GPU KMeans:

```bash
python scripts/prepare_jointivf.py \
  --data /path/to/dataset --nlist 10000 \
  --train-sample 640000 --kmeans-iterations 25 \
  --device cuda:0 --metric ip --kmeans-backend gpu
```

The sample, seed, iteration count, and final Raw IVF schema are the same. GPU floating-point and tie behavior may produce different centroids; this is explicitly allowed and evaluated as a new initialization.

### 3. Run NEMO-IVF

```bash
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python scripts/query_driven_ivf.py run --dataset t2i1m --device cuda:0
```

Useful actions:

```text
init / train / organize / export / evaluate / state / smoke /
run / public / summary / external
```

The main candidate is always NQC+OMC R1. Multi-round, second-seed, and public workflows exist only for frozen analysis and are not required for the default algorithm.

### 4. Compact and optimize evaluation

`src/ood_anns/compact_ivf.py` reads and writes versioned CSR NPZ/BIN while preserving every valid cell ID in its original order. The optimized C++ evaluator uses CSR and stable open-addressing deduplication. Override binaries only when needed:

```bash
export NEMO_IVF_BINARY=/path/to/test_joint_ivf_pipeline_opt
export GPU_KMEANS_BINARY=/path/to/gpu_kmeans_ivf
```

## Validation highlights

- **WebVid-2.5M, seed42, official 10K queries**: optimized NEMO-IVF outperformed CORAL at all nine CORAL Recall anchors, with **+24.91% mean QPS improvement**.
- **Native GPU KMeans on the same WebVid sample**: **4.78 seconds vs 1,791.10 seconds**, approximately **374×** faster, with CPU/GPU objective ratio **1.0000062**.
- CSR reduced the LAION full-method NPZ from **9,354 MiB to 147.85 MiB** and BIN from **9,278 MiB to 71.52 MiB**.

These are specific configurations, not universal claims. Dataset, seed, metric, build-query supervision, backend, and build cost all matter. See [RESULTS.md](docs/RESULTS.md) for details and negative results.

## Reproducibility and scope

NEMO-IVF uses target-distribution build queries and exact top-100 GT. It does not prove generalization to unknown OOD distributions, universal superiority over CORAL, or stable gains from multi-round adaptation. R1 is recommended because multi-round results were inconsistent across datasets.

Datasets, PATs, checkpoints, indexes, and run artifacts are intentionally excluded from this repository. Public evaluation data used historically is not an untouched holdout.
