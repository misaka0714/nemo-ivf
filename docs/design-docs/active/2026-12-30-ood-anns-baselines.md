# Unified OOD-ANNS Baseline Comparison

Status: approved approach, pending written-spec review
Date: 2026-12-30
Branch: `feature/ood-anns-baselines`

## 1. Objective and scope

Add reproducible comparisons among NEMO-IVF, CORAL, RoarGraph, and CDMG+ on T2I, LAION, and WebVid. T2I-10M is the primary T2I scale; T2I-1M is an auxiliary scale and must not be mixed into the same table.

The approved approach is **native-backend reproduction with a common data and supervision budget**. A CORAL-backend replay may be added later as an engineering analysis, but it is not an official RoarGraph or CDMG+ result.

Initial scope excludes additional OOD methods, new NEMO-IVF training, new seeds, and a new raw-IP NEMO-IVF T2I state.

## 2. Evidence and current gaps

The current repository has an official CORAL adapter only. The local CORAL checkout can parse `roar` and `cdmg` graph files, but no local RoarGraph/CDMG+ indexes or official result curves were found.

Official source snapshots for the design are:

- RoarGraph: `https://github.com/matchyc/RoarGraph`, commit `7c9ef95dcb9b1022a2e3b8dfee55409ad73c605e`.
- CDMG: `https://github.com/Lsyhprum/CDMG`, commit `49cea604cc141ef5e2b84718564ca66a07baf200`.

The CDMG public fusion path computes `base + mean(neighboring historical queries)` with `anchor_num=15`, matching the published CDMG+ fusion definition. Reports must identify this exact source commit and path rather than treating an arbitrary `cdmg.index` as CDMG+.

Important incompatibilities found during design:

1. NEMO-IVF T2I uses standalone L2, while official RoarGraph examples and prebuilt indexes use raw-IP.
2. NEMO-IVF WebVid uses 1M build queries, while the official WebVid RoarGraph index uses 2.5M training queries.
3. CORAL's loader can truncate graph degree and replaces official entry/search behavior. Its GPU timing also has a different boundary from the official CPU search.
4. RoarGraph and NEMO-IVF use different GT container layouts even when both contain top-100 IDs.

Consequently, downloading official graphs and running them through CORAL is not a valid primary comparison.

## 3. Frozen data protocol

For each dataset, all methods must use exactly the same:

- base vectors and base SHA256;
- build-query file/subset and SHA256;
- exact build-query top-100 GT and metric;
- public evaluation query file and SHA256;
- exact evaluation top-100 GT IDs and metric;
- `normalize=false` setting.

The build-query budgets are inherited from the existing NEMO-IVF states:

| Dataset | Build queries | Metric | Evaluation queries |
|---|---:|---|---:|
| T2I-1M | 100K | standalone L2 | 10K public |
| T2I-10M | 1M | standalone L2 | 10K public |
| LAION-10M | 1M | raw-IP | 10K public |
| WebVid-2.5M | 1M | raw-IP | official 10K |

Validation curves may be used only to audit existing NEMO-IVF states. No new parameter selection is allowed on public queries. Existing public evaluations remain frozen confirmations, not untouched holdouts.

A preflight manifest must prove every hash and shape before any full build. If the base or queries differ, the comparison stops rather than silently substituting another dataset.

## 4. Method-specific construction

### 4.1 NEMO-IVF and CORAL

Reuse the existing frozen NQC+OMC R1 states and CORAL indexes after verifying their data and build-query manifests. Do not retrain NEMO-IVF, alter membership, or select new parameters for this comparison.

### 4.2 RoarGraph

Use the official `test_build_roargraph` and `test_search_roargraph` binaries. Baseline construction parameters are:

```text
M_sq=100, M_pjbp=35, L_pjpq=500
```

Build with the common build-query top-100 GT. Record build threads, wall time, index bytes, peak RSS, source commit, and all command arguments.

For LAION, an official prebuilt index may be reused only if its base, build-query budget, GT, metric, and construction parameters are proven identical. Otherwise, rebuild it. The official WebVid 2.5M-query index is excluded from the primary 1M-budget table.

For T2I, the primary result is explicitly named **RoarGraph-L2 adaptation**. It uses the common standalone base and L2 GT, not the official raw-IP prebuilt graph.

### 4.3 CDMG+

Use the official CDMG fusion path and binaries. The construction record must include:

```text
anchor_num=15, M_sq=100, M_pjbp=35, L_pjpq=500
```

The fusion artifact is derived from the common base and build queries. Search uses the original, unmodified base vectors. The official fusion script's hard-coded paths and output-name inconsistency must be replaced by parameterized commands without changing the numerical operation.

For T2I, the result is explicitly named **CDMG+ L2 adaptation**. The official query-to-query IP fusion-neighbor rule is retained, while graph construction and final evaluation use standalone L2. This is an implementation adaptation, not a claim to reproduce the published raw-IP T2I configuration.

No prebuilt CDMG+ index is assumed to exist.

## 5. Search protocol

Use official native search binaries for RoarGraph and CDMG+. Search always returns top-100, even if an upstream example defaults to top-10.

Record a common, sufficiently wide L grid so that every method can cover the fixed Recall anchors where feasible. The initial graph-search grid follows the official RoarGraph range from 10 through 2000, including its finer low-L points. Do not shrink the grid after seeing which method wins.

Record for every run:

- source commit and binary SHA256;
- index SHA256 and maximum degree;
- query/GT hashes and metric;
- L, top-k=100, backend, hardware, and thread count;
- warmup and repeat count;
- wall time, official QPS field, visited/NDC, and Recall@100 recomputed by the common evaluator;
- complete returned labels for a sampled correctness subset and for all points when storage permits.

RoarGraph's native example uses threaded CPU search; the CDMG script uses its serial CPU path. These facts must appear next to QPS. Native CPU-versus-GPU QPS is a system-level comparison, not a strictly controlled same-hardware algorithm comparison.

## 6. Unified metrics

### 6.1 Accuracy and work

The common evaluator computes Recall@100 from returned IDs and the shared evaluation GT IDs. Upstream Recall fields are retained for cross-checking but are not the sole source of truth.

Report both:

- Recall@100–QPS;
- Recall@100–NDC/visited, with NEMO-IVF posting scans and route-centroid scoring identified separately.

### 6.2 Fixed anchors

Predeclare:

```text
0.50, 0.70, 0.80, 0.85, 0.90, 0.95, 0.99
```

Interpolate only inside each method's measured Recall range. Mark uncovered anchors as uncovered; never extrapolate or drop a method selectively to improve a summary. Provide an anchor-coverage table alongside every aggregate.

### 6.3 Timing boundaries

Report native steady-state search QPS using each official timed region and disclose that region. For NEMO-IVF, report both:

```text
route compute + exact
route compute + route write + exact
```

The first supports native steady-state comparison; the second preserves the existing NEMO-IVF file-based system metric. CORAL's native timing boundary must be documented rather than assumed identical to the official CPU binaries.

Use fixed warmup and repeat rules for each backend family, retain every repetition, and report median timing for new comparisons. Index/data loading and Recall calculation are excluded from steady-state search but reported separately.

### 6.4 Offline costs

Report separately:

- shared build-query exact-GT computation;
- CDMG+ fusion-neighbor search and fusion artifact construction;
- RoarGraph/CORAL graph construction;
- NEMO-IVF Raw IVF, NQC training, and OMC organization;
- index bytes, peak RSS/GPU memory, and build-query budget.

Shared GT work is shown once as shared preprocessing and is not repeatedly charged to every method. It must not be hidden from the total-system discussion.

## 7. Implementation structure

Add a small adapter layer rather than vendoring the official repositories:

- `src/ood_anns/ood_baselines.py`: source/index manifests, command construction, format validation, log parsing, common metrics, and anchor interpolation;
- `scripts/prepare_ood_baselines.py`: data/GT preflight, official binary build checks, and small-format fixtures;
- `scripts/evaluate_ood_baselines.py`: native build/search execution, resumable manifests, and unified aggregation;
- `configs/ood_baselines/*.json`: frozen dataset, source, build, search, and anchor declarations;
- `tests/test_ood_baselines.py`: fbin/ibin conversion, manifest mismatch rejection, log parsing, Recall@100, NDC, interpolation, and uncovered-anchor behavior.

External locations are parameterized with `ROARGRAPH_ROOT`, `CDMG_ROOT`, and `OOD_BASELINE_INDEX_ROOT`. Datasets, indexes, binaries, checkpoints, logs, and generated curves remain outside Git.

The existing CORAL adapter remains separate. Do not silently route RoarGraph or CDMG+ through `external_baseline.py`'s CORAL-only path.

## 8. Execution stages after spec approval

1. **Preflight**: pin source commits, compile official binaries, verify data/GT hashes and formats, and generate a machine-readable plan without starting full builds.
2. **Small-scale smoke**: build/search a small fixture, compare native Recall with the common evaluator, and test resume behavior.
3. **Required index construction**: build the L2 adaptations and any raw-IP indexes not proven reusable, with per-stage manifests and build costs.
4. **Native search**: run the frozen L grid on public 10K queries, retain raw logs and timing repeats, and recompute Recall@100.
5. **Aggregation**: produce coverage tables, Recall–QPS/NDC curves, build-cost tables, and a report separating native-system and hardware-neutral conclusions.

A later CORAL-backend replay requires a separate design note and explicit degree/entry/timing differences. It is not part of the initial acceptance matrix.

## 9. Stop and reporting rules

Stop the affected comparison when:

- base, build-query, public-query, GT, metric, or shape validation fails;
- a graph cannot be shown to originate from the declared method and build budget;
- CDMG+ fusion inputs or L2 adaptation semantics differ from this specification;
- an index requires silent degree truncation or an unofficial search path to produce a headline result.

Out-of-memory handling may change execution batch or device, but never base data, nprobe/L, GT, query count, or search semantics. Record any resource-related change.

If high Recall remains uncovered after the declared L grid, report it. Do not create an unbounded parameter search. Negative or incomplete baseline results are valid deliverables.

## 10. Deliverables

- reproducible manifests and official-source references;
- native RoarGraph and CDMG+ build/search adapters;
- common Recall@100/NDC/QPS evaluation with tests;
- per-dataset raw and aggregated CSV/JSON outside Git;
- a final comparison report with anchor coverage, timing boundaries, build costs, negative results, and L2-adaptation labels;
- no datasets, generated indexes, binaries, credentials, or large run artifacts committed to Git.

No remote push is implied by this design. A separate user request is required before publishing the branch or results.
