# OOD-ANNS Baseline Results: Current Completed Evidence

Status: partial results, not a completed full-matrix evaluation
Date: 2026-12-30
Branch: `feature/ood-anns-baselines`

## 1. Scope and evidence status

This report contains only results that are complete at the time of writing:

- T2I-1M: RoarGraph and CDMG+ each have one complete 38-point native search curve.
- WebVid-2.5M: RoarGraph has three complete curves; CDMG+ has two complete curves.
- T2I-10M and LAION-10M: RoarGraph/CDMG+ indexes and build manifests are complete, but native search curves have not been produced. No performance conclusion is reported for those new baselines.
- NEMO-IVF and CORAL reuse existing frozen public evaluation curves. No NEMO-IVF retraining or new seed was performed.

The T2I RoarGraph/CDMG+ results are explicitly **L2 adaptations**, built using the same standalone base, build queries, and exact top-100 L2 GT. They are not the official raw-IP prebuilt-index results.

WebVid uses the verified official 1M `query.train.fbin` subset, not the official 2.5M-query prebuilt RoarGraph index. Base/public-query/public-GT checks passed. The verified 1M training subset is not a direct prefix of `webvid.query.train.2.5M.fbin`; this is recorded as a data-lineage warning rather than silently treating it as a prefix.

## 2. Evaluation protocol

- Public evaluation query count: 10,000 per dataset.
- Primary accuracy: Recall@100 recomputed independently from per-L returned labels and shared GT IDs.
- Fixed anchors: 0.50, 0.70, 0.80, 0.85, 0.90, 0.95, 0.99.
- Only measured ranges are interpolated. Uncovered anchors remain uncovered.
- QPS is native-backend system throughput, not a controlled same-hardware algorithm comparison.
- RoarGraph uses its native CPU search with 16 threads; CDMG+ uses the released serial CPU path. NEMO-IVF and CORAL use their GPU backends.
- NEMO-IVF QPS in the tables uses `route compute + exact`. The existing file-based series including route write remains available separately.
- NDC/work is reported separately from QPS. NEMO-IVF values are exact posting scans and exclude route-centroid scoring. NEMO-IVF also uses `overfetch=2` and Top-200 candidates before stable deduplication, whereas the graph results use Top-100. NDC therefore supports workload analysis, not an independently normalized algorithm-efficiency ranking.

Official sources:

- RoarGraph commit `7c9ef95dcb9b1022a2e3b8dfee55409ad73c605e`.
- CDMG commit `49cea604cc141ef5e2b84718564ca66a07baf200`.

The official searchers were extended only to write per-L labels after the timed region. RoarGraph warmup was bounded by `min(100, query_count)` to support small smoke tests. CDMG fusion uses FP32 GPU matrix multiplication and Top-15 query neighbors instead of the official CPU FAISS route, preserving the same fusion definition. Search uses the official native binaries and original, unfused base vectors.

## 3. T2I-1M: complete first-round comparison

### Recall@100–QPS

| Recall@100 | NEMO-IVF | CORAL | RoarGraph-L2 | CDMG+ L2 |
|---:|---:|---:|---:|---:|
| 0.90 | 104,498 | 81,399 | 29,375 | 2,913 |
| 0.95 | 64,598 | 52,423 | 18,155 | 1,601 |
| 0.99 | 16,932 | uncovered | 5,642 | 388 |

At Recall@100=0.95, NEMO-IVF is 1.23x CORAL, 3.56x RoarGraph, and 40.36x CDMG+ by native QPS. At 0.99, NEMO-IVF is 3.00x RoarGraph; CORAL does not cover this anchor.

Measured ranges:

- RoarGraph: 0.875401–0.99616.
- CDMG+: 0.858501–0.994171.

### Work at the same anchors

| Recall@100 | NEMO-IVF exact posting scans | RoarGraph distance computations | CDMG+ distance computations |
|---:|---:|---:|---:|
| 0.90 | 11,267 | 2,821 | 2,726 |
| 0.95 | 24,623 | 4,558 | 4,649 |
| 0.99 | 99,934 | 13,207 | 14,562 |

NEMO-IVF's higher QPS does **not** come from performing fewer distance computations. It scans substantially more postings at these Recall points while retaining a large GPU execution advantage. The graph and IVF work metrics also have different candidate and termination rules, so they must not be interpreted as directly interchangeable operation counts.

## 4. WebVid-2.5M: completed-repeat comparison

RoarGraph QPS is the median of three complete runs; CDMG+ QPS is the median of the two completed runs available at the time of writing. A third CDMG+ run was still in progress and is excluded from this report rather than backfilled or estimated.

### Recall@100–QPS

| Recall@100 | NEMO-IVF | CORAL | RoarGraph 1M-query reproduction | CDMG+ |
|---:|---:|---:|---:|---:|
| 0.85 | 36,652 | 30,425 | 13,385 | 821 |
| 0.90 | 21,832 | 16,793 | 8,687 | 501 |
| 0.95 | 9,586 | uncovered | 4,498 | 216 |

NEMO-IVF relative to RoarGraph is 2.74x at 0.85, 2.51x at 0.90, and 2.13x at 0.95. Relative to CORAL, NEMO-IVF is 1.20x at 0.85 and 1.30x at 0.90; CORAL does not cover 0.95.

Measured ranges:

- RoarGraph: 0.834741–0.987679.
- CDMG+: 0.812144–0.976247.

### Work at the same anchors

| Recall@100 | NEMO-IVF exact posting scans | RoarGraph distance computations | CDMG+ distance computations |
|---:|---:|---:|---:|
| 0.85 | 22,881 | 3,075 | 3,302 |
| 0.90 | 40,237 | 4,651 | 5,344 |
| 0.95 | 86,332 | 9,069 | 11,985 |

As on T2I-1M, NEMO-IVF performs more posting work but obtains higher native QPS. The CDMG+ QPS ratios are dominated by its serial CPU implementation and must not be presented as a pure algorithmic 40x advantage for NEMO-IVF.

## 5. Build artifacts and costs

All eight required indexes were built successfully and have SHA256 manifests. Times below are separate operations, not a claim of complete system cost.

| Dataset | RoarGraph build seconds | RoarGraph MiB | CDMG+ graph-build seconds | CDMG+ fusion seconds | CDMG+ MiB |
|---|---:|---:|---:|---:|---:|
| T2I-1M | 31.82 | 112.78 | 31.72 | 18.06 | 100.89 |
| T2I-10M | 421.38 | 1,154.09 | 335.59 | 733.84 | 1,038.62 |
| LAION-10M | 1,161.88 | 1,033.04 | 987.68 | 726.33 | 875.08 |
| WebVid-2.5M | 274.79 | 265.96 | 205.54 | 197.16 | 195.28 |

CDMG+ fusion uses the exact official `base + mean(15 neighboring historical queries)` definition. Shared exact-GT generation, NEMO-IVF Raw IVF/NQC/OMC construction, and other preprocessing costs remain separate. No shared-GT cost is hidden or repeatedly charged to every method.

## 6. Completed implementation and validation

Implemented and tested:

- dataset/base/query/GT shape and SHA256 preflight;
- official GT container conversion for both RoarGraph and CDMG+;
- native graph build/search adapters with resumable manifests;
- per-L label output and independent Recall@100 verification;
- QPS/NDC parsing and fixed-anchor interpolation;
- NEMO-IVF/CORAL curve import;
- build-cost aggregation and Recall–QPS/NDC plots.

The complete test suite contains **72 passing tests**. Small smoke tests, CPU/GPU fusion equivalence checks, and full-label equivalence checks passed.

## 7. Limits and unfinished work

- T2I-10M and LAION-10M RoarGraph/CDMG+ search results are absent, so no cross-method conclusion is made for them.
- T2I-1M RoarGraph/CDMG+ currently has one repetition; these are first-round results.
- WebVid CDMG+ has two completed repetitions, not three.
- Native CPU/GPU QPS is a system comparison, not a same-hardware proof.
- The L2 RoarGraph/CDMG+ adaptations must not be described as the official raw-IP prebuilt-index evaluation.
- CORAL's `avg_hops` is not treated as the same NDC metric as RoarGraph/CDMG+ or NEMO-IVF posting scans.

Raw commands, labels, timers, and aggregated measurements are stored locally under `runs/ood_baselines/`. Datasets, generated indexes, PATs, and large run artifacts are intentionally excluded from Git.
