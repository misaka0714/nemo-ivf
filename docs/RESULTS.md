# NEMO-IVF Validation Results

This page summarizes selected completed validations. Results are configuration-specific and should not be interpreted as universal guarantees.

## 1. WebVid-2.5M

Protocol: 2,505,000×512 base vectors, 1M build queries, official 10K evaluation queries, raw-IP, `nlist=10000`, seed42, and NQC+OMC R1.

Optimized NEMO-IVF versus official CORAL:

| Recall anchor | QPS change | Recall anchor | QPS change |
|---:|---:|---:|---:|
| 0.760363 | +43.45% | 0.877403 | +24.83% |
| 0.790280 | +10.78% | 0.893400 | +28.44% |
| 0.814983 | +15.20% | 0.908941 | +31.72% |
| 0.837844 | +18.93% | 0.921509 | +29.62% |
| 0.859530 | +21.24% | **Mean** | **+24.91%** |

All nine anchors were positive. The unoptimized full method averaged +10.40% with one negative anchor; CSR and stable open-addressing deduplication increased the mean implementation gain to 13.51%.

Under the same optimized backend:

- full method versus navigation-only: **+65.68% mean QPS**;
- full method versus Raw: **+158.82% to +228.20%** on six jointly covered anchors;
- navigation-only versus Raw: **+57.02% to +94.43%** on those anchors.

Build costs remain material: navigation training plus OMC organization took 293.67 seconds versus CORAL indexing at 135.64 seconds, with an additional 1,791.10 seconds for CPU Raw KMeans. Online advantage must therefore be evaluated separately from total build cost.

## 2. Native GPU KMeans

Using the same 640K WebVid sample, 10,000 centroids, 25 iterations, and seed42:

- CPU `faiss.Kmeans`: **1,791.10 seconds**;
- native GPU `Clustering + GpuIndexFlatL2`: **4.78494 seconds**;
- speedup: **374.32×**;
- final sample objective ratio (GPU/CPU): **1.00000621**.

Raw retrieval quality was nearly unchanged. QPS differences on six jointly covered anchors were only +0.14% to +0.70%, consistent with timing variation rather than a quality claim.

## 3. Cross-dataset frozen algorithm results

Under the optimized backend, full-method versus navigation-only validation gains were:

- T2I-1M: **+3.99%**;
- T2I-10M: **+23.45%**;
- LAION-10M raw-IP: **+54.27%**.

Relative to Raw IVF, T2I gains were large, but LAION had uncovered high-Recall anchors and was therefore reported only as per-anchor ranges. Public evaluation was a frozen confirmation on historically used data, not an untouched holdout.

Multi-round R2/R3 results were inconsistent: degradation on T2I-1M, near-flat or negative changes on T2I-10M, and a modest positive result on LAION. R1 is consequently the default.

## 4. Compact storage and online implementation

For the LAION full method, CSR changed:

- NPZ: **9,354.27 MiB → 147.85 MiB**;
- BIN: **9,277.94 MiB → 71.52 MiB**;
- median index-read time: **5.91 s → 0.046 s**;
- median peak RSS: **49.50 GiB → 40.51 GiB**.

Stable open-addressing deduplication achieved approximately 6.3×–10.0× speedup within the deduplication stage and 1.01×–2.82× speedup for representative exact workloads.

CSR does not reduce effective FAISS GPU posting work, list concentration, or exact distance count. Startup improvements also varied by dataset, with T2I-10M showing no stable total-startup improvement.

## 5. Negative results and limits

NEMO-IVF did not universally outperform CORAL on the original T2I/LAION validations. LAION remained materially behind CORAL at jointly covered anchors and showed extreme list concentration. Build-query supervision and exact-GT generation add real offline costs, and a single seed does not prove stability or generalization.

Detailed reports remain in the original research documentation:

- `2026-12-22-query-driven-ivf-cross-dataset.md`
- `2026-12-23-query-driven-ivf-engineering-results.md`
- `2026-12-23-webvid25m-coral-comparison.md`
- `2026-12-23-gpu-ivf-kmeans-results.md`

These files are documentation references, not packaged datasets or run artifacts.

## 6. OOD-ANNS baseline results

The current completed RoarGraph/CDMG+ evidence is summarized in [OOD-ANNS Baseline Results](design-docs/active/2026-12-30-ood-anns-baseline-results.md).

- T2I-1M has one complete 38-point curve for each new baseline. At Recall@100=0.95, NEMO-IVF is 1.23x CORAL, 3.56x RoarGraph, and 40.36x CDMG+ by native-backend QPS.
- WebVid has three RoarGraph runs and two completed CDMG+ runs. NEMO-IVF is 2.74x RoarGraph at Recall@100=0.85 and 2.13x at 0.95; it is 1.20x and 1.30x CORAL at 0.85 and 0.90.
- T2I-10M and LAION-10M baseline indexes are complete, but their native search curves are not yet available and no performance conclusion is made.

These are system-level CPU/GPU comparisons, not controlled same-hardware algorithm rankings. T2I graph results are L2 adaptations, and NEMO-IVF performs more exact posting scans at the reported anchors despite its higher QPS. The detailed report includes NDC, repeat counts, build costs, source commits, data-lineage checks, and unfinished-work limitations.
