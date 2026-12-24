# NEMO-IVF Algorithm

## 1. Problem definition

NEMO-IVF addresses a systems question rather than a vector-transformation question:

> Given historical build queries and their exact nearest neighbors, can query supervision improve IVF navigation and list organization without changing the original vectors or final retrieval metric?

The default method is **NQC + OMC, single round R1**. Multi-round adaptation is analysis-only and is not part of the recommended algorithm.

Two query representations are intentionally separated:

- **Navigation query** `P(q)`: selects IVF cells only.
- **Raw query** `q`: performs final exact L2 or raw-IP ranking against unchanged base vectors.

No coordinate transformation is applied to base vectors. “Moving a vector” means changing list membership only.

## 2. Notation

- `C0`: Raw centroids.
- `A0`: Raw single-home assignments.
- `x`: a base vector.
- `P_x`: its one or two actual positions.
- `Q_x`: build queries whose top-100 GT contains `x`.
- `S_M(q)`: top-M cells selected by the navigation model, with `M ∈ {32,64}` for organization.
- `v_M(j)`: number of queries visiting cell `j`.

## 3. NQC navigation

### 3.1 Parameterization

```text
P(q) = q + W2 GELU(W1 LN(q) + b1) + b2
C_nav = C0 + ΔC
```

The final projector layer and bias are zero initialized. Raw `C0` is frozen.

Scores are:

- raw-IP: `P(q)^T C_nav,j`;
- L2: `-||P(q) - C_nav,j||²`.

The L2 linearized implementation retains the centroid norm term. Final exact retrieval does not use `P(q)`.

### 3.2 Navigation modes

| Mode | Query projector | Centroid delta |
|---|---|---|
| N0 | Identity, frozen | Zero, frozen |
| NQ | Trained | Zero, frozen |
| NC | Identity, frozen | Trained |
| NQC | Trained | Trained |

NQC is the default because it represents the complete method, not because every ablation proves it is always necessary.

### 3.3 Training objective

```text
L = L_CE + L_hard_coverage + 0.1 L_budget + L_swap_efficiency
```

For Raw single-home membership, each of the 100 GT relations contributes total weight `1/100`. For two-position membership, each position receives half of that weight. Coverage is computed over the union of positions, so a duplicated hit counts once.

Frozen schedule:

- AdamW, learning rate `1e-3`, weight decay `1e-4`;
- gradient clipping `5.0`;
- batch size `64`;
- nprobe schedule `32, 64, 128, 256`;
- four complete epochs for initial training;
- final-epoch checkpoint only, no validation checkpoint selection;
- one additional build traversal only for predefined multi-round analysis.

## 4. OMC membership organization

### 4.1 Organization modes

| Mode | Legal positions per base vector |
|---|---|
| O0 | Raw single home, unchanged |
| OM | Exactly one position; Raw home may be removed |
| OC | Raw home is mandatory; at most one additional position |
| OMC | One or two distinct positions; Raw home is optional |

OMC is the default. `support < 5` vectors retain their current membership.

### 4.2 Candidate generation

For each vector with `support >= 5`:

1. For every related query, exclude the vector itself and count the Raw homes of the other 99 GT vectors.
2. The most frequent cells receive demand votes; ties split one vote.
3. Take the top four demand cells, then add Raw home and current actual positions.
4. Evaluate at most seven cells and at most 28 one- or two-position combinations.

Invalid padding, duplicate positions, and combinations violating OM/OC/OMC are excluded.

### 4.3 Unique coverage and costs

For `M ∈ {32,64}`:

```text
G_M = Σ_x Σ_{q∈Q_x} 1[P_x ∩ S_M(q) ≠ ∅]
D_M = Σ_j v_M(j) · list_size_j
K   = Σ_x (|P_x| - 1)
```

A GT relation hit through two positions counts once toward `G_M`; each actual posting still contributes to list length and scan cost.

Copy budget:

```text
K_max = ceil(N · 323279 / 10004480)
```

LAION is pinned to `323279` to avoid floating-point ceil differences. WebVid-2.5M uses `80946`.

Single-round budgets are recomputed under the current navigation:

```text
G_floor,M = G_M(θ, A0)
D_cap,M   = floor(1.06 · D_M(θ, A0))
```

Different navigation models can therefore have different absolute budgets, but all use the same frozen 6% rule.

### 4.4 Deterministic greedy reconstruction

**Stage A — resource preparation**

Accept only combinations for which both coverage measures are nondecreasing, both posting costs are nonincreasing, copies are nonincreasing, and posting or copies strictly decrease. Save each vector’s Stage-B priority.

**Stage B — one coverage-improvement pass**

Visit vectors by descending priority and ascending vector ID. Accept a combination only if it satisfies global coverage floors, posting caps, and copy cap, and if it improves coverage or reduces posting/copies at equal coverage.

Candidate ordering is deterministic:

1. maximize `ΔG32 + ΔG64`;
2. minimize `ΔD32 + ΔD64`;
3. minimize `ΔK`;
4. ascending first and second cell IDs.

Every accepted state is feasible and total coverage does not decrease. No global-optimality claim is made.

## 5. Complete R1 pseudocode

```text
Input: raw base/query/GT, verified Raw IVF A0=(C0, raw_home)
Output: NQC navigation θ, OMC membership A1, exported IVF index

prepare support, inverted GT relations, and demand_top4
θ = train_navigation(A0, NQC, epochs=4)
routes = top64(θ, build_queries)

G_floor[M] = coverage(θ, A0, M)              # M=32,64
D_cap[M]   = floor(1.06 · posting_cost(θ, A0, M))
K_cap      = dataset_copy_cap

A1, priority = stage_A(A0, candidates(A0), G_floor, D_cap, K_cap)
A1           = stage_B(A1, priority, G_floor, D_cap, K_cap)

assert every vector has one or two distinct positions
assert support<5 membership is unchanged
assert coverage >= G_floor, posting <= D_cap, copies <= K_cap
materialize A1 and save model/routes/index hashes
evaluate original query/base exact search on preassigned routes
```

## 6. Compact representation and retrieval

Dense `(nlist, max_list_size)` storage is replaced by versioned CSR:

```text
offsets:  int64[nlist + 1]
postings: int32[ntotal]
```

NPZ additionally stores centroids, actual home assignments, and copy targets. Existing indexes are converted without reordering:

```text
postings[offsets[cell]:offsets[cell+1]] == old_lists[cell, :size]
```

CSR reduces disk, host memory, and loading costs. It does not reduce the effective FAISS GPU posting count or exact distance work because FAISS already builds compact GPU lists.

Retrieval uses preassigned routes, raw query/base exact FP32 search, `overfetch=2`, and stable first-occurrence deduplication before Top-100 selection. Main timing includes route computation, route-file writing, and exact search; it is a file-based evaluation pipeline, not a deployed-service latency claim.

## 7. Scope and negative results

NEMO-IVF uses target-distribution build queries and exact GT. It does not establish:

- universal OOD generalization;
- universal superiority over CORAL or CORAL-skip2;
- mathematical necessity of every NQC/OMC component;
- stable multi-round gains;
- global optimality of greedy membership reconstruction;
- reduced build cost in every dataset.

R1 is recommended because R2/R3 results were inconsistent. LAION additionally showed extreme list concentration, which CSR alone cannot solve. Query-supervision, exact-GT computation, Raw IVF construction, navigation training, and membership reconstruction must all be included when judging total system cost.
