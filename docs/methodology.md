# Methodology

Parameter values are in [configs/frozen_primary_analysis.yaml](../configs/frozen_primary_analysis.yaml). They were set after a pilot run and before the full-corpus group comparisons. Later corrections are listed at the end of this page.

## Parsing and segments

Each SymbTr TXT row is assigned to one class (`src/preprocessing/parser.py`):

| Row | Treatment |
|---|---|
| Note with positive Koma53 and duration, including ornamented notes | Added to the melody as its notated main note |
| Rest | Ends the current segment |
| Malformed note | Ends the current segment |
| Grace note without duration | Skipped; the melody continues |
| Usul, tempo or grouping row | Skipped; the melody continues |

Transitions are counted only between consecutive notes of the same segment. Makam, form, usul and composer come from the file name.

## Inclusion

A piece enters the core corpus if it has makam and form labels, at least 20 valid notes, at least two distinct pitches and at least one transition between different pitches. The didactic labels `seyir` and `ornek_oz` are excluded, and one copy of each exact musical duplicate is kept.

- **Experiment A (forms):** forms with at least 30 core pieces.
- **Experiment B (makams):** the 20 most frequent makams, each with at least 20 core pieces.

## Networks and measures

Nodes are the Koma53 pitches that occur in the piece, at their octave. The weight w_ij counts transitions from i to j. Self-loops are removed; pitches without edges remain. Sensitivity variants keep self-loops or fold octaves (Koma53 mod 53).

With n nodes, m edges and out-degree k_i:

| Measure | Definition |
|---|---|
| Density | d = m / (n(n − 1)) |
| Reciprocity | ρ = (r − d) / (1 − d), where r is the share of reciprocated edges |
| Raw weighted reciprocity | r_w = Σ min(w_ij, w_ji) / Σ w_ij |
| Normalised weighted reciprocity | ρ_w = (r_w − r_NM) / (1 − r_NM), where r_NM is the mean of r_w under Null B |
| Mean node entropy | Mean over all n nodes of H_i = −Σ_j p_ij ln p_ij / ln k_i, with p_ij = w_ij / Σ_j w_ij and H_i = 0 if k_i ≤ 1 |
| Global efficiency | E = Σ_{i≠j} (1 / d_ij) / (n(n − 1)), with directed shortest paths |
| Weighted global efficiency | The same, with transition counts as edge lengths |

Raw and normalised weighted reciprocity are different quantities and are not compared with each other. The convention H_i = 0 for k_i ≤ 1 is a choice of this project, because the reference article does not define that case. Using counts as lengths follows the reference study; with inverse counts, which are analysed as a sensitivity condition, frequent transitions are short instead.

## Null models

| Null | Procedure | Preserved |
|---|---|---|
| A | Each node's edges are re-targeted to distinct random nodes | Out-degrees and outgoing weights |
| B | Each node's outgoing weights are permuted over its edges | Edge set and outgoing weights |
| A_MS (sensitivity) | Directed double-edge swaps | In-degrees and out-degrees |

There are 100 draws per piece and model. Density and mean node entropy are unchanged by all three models, and unweighted measures are unchanged by B, so those combinations are not interpreted. Null A approximates the rewiring described by Di Marco et al.; the original algorithm was not available.

## Representations

For consecutive notes in a segment, Δ is the pitch difference in commas and b = |Δ| mod 53.

- **R1 (53 values):** counts of b, L2-normalised. Repeated notes and exact octaves are in bin 0.
- **R2 (106 values):** counts of b, separately for ascending and descending steps, L2-normalised. Repeated notes are omitted.
- **R3 (19 values):** for each third of the piece, duration-weighted mean and standard deviation of pitch and the shares of ascending and descending steps; for the whole piece, first and last pitch, range, mean absolute interval, slope, total duration and duration-weighted centroid.

## Statistical analysis

| Analysis | Method | Status |
|---|---|---|
| Group differences for the seven measures | Kruskal–Wallis test with ε²; Wald test in regression models adjusted for the other factor and piece length | Confirmatory; Holm correction over seven measures in each family |
| Pairs of groups | Mann–Whitney test with Cliff's δ and bootstrap intervals; adjusted contrasts | Post hoc; Holm-corrected |
| Form × makam interaction | Full-rank cell-means model against the additive model, for cells with at least five pieces | Exploratory |
| Comparisons within strata | Stratified permutation tests (5,000 permutations) | Exploratory |
| Unequal group sizes | Balanced subsampling (200 replicates) | Exploratory |
| Representation benchmark | SVM, logistic regression, k-nearest neighbours and random forest in nested 5 × 5 cross-validation; composer-disjoint folds; macro-F1 | Exploratory |
| Similarity | PERMANOVA, dispersion tests, neighbour agreement, centroid distances | Exploratory |
| Embeddings | UMAP; graph2vec, re-implemented with Weisfeiler–Lehman labels | Exploratory |

Regression models are negative binomial for node count, fractional logit for measures between 0 and 1, and least squares with HC3 errors for reciprocity measures.

## Corrections after the configuration was frozen

1. Mean node entropy was changed from nodes with k_i ≥ 2 to all nodes, to follow the definition in the reference article. The earlier convention remains as a sensitivity analysis. The choice affects conclusions about entropy.
2. Within-stratum permutations were increased from 1,000 to 5,000, because 1,000 cannot reach the Holm threshold for 190 pairs.
3. The interaction test was replaced by a full-rank formulation, because the first one was rank-deficient.

## References

- Garlaschelli, D., & Loffredo, M. I. (2004). Patterns of link reciprocity in directed networks. *Physical Review Letters, 93*, 268701. doi:10.1103/PhysRevLett.93.268701
- Latora, V., & Marchiori, M. (2001). Efficient behavior of small-world networks. *Physical Review Letters, 87*, 198701. doi:10.1103/PhysRevLett.87.198701
- Narayanan, A., et al. (2017). graph2vec: Learning distributed representations of graphs. arXiv:1707.05005
- Squartini, T., Picciolo, F., Ruzzenenti, F., & Garlaschelli, D. (2013). Reciprocity of weighted networks. *Scientific Reports, 3*, 2729. doi:10.1038/srep02729

The dataset and the reference study are cited in the [README](../README.md#how-to-cite).
