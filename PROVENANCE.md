# Provenance, Protocol Hashes, and Paper Mapping

This document records the complete hash lineage between:

1. **Historical executed runs (`historical_executed`)** that produced Table 3
   and `results/matched/audit_summary.json` (mixed provenance: `v2.1` for five
   pairs, `v2.1.1` setup-only CONFIG-alias patch for Meta-IFD).
2. **Archived pre-anonymization `v2.1.1` identifiers** originally embedded in
   commit `74f4313f9a735324961d57ccd48f0509d2b9ef7e`.
3. **Public post-anonymization `v2.1.1` notebooks/configs (`public_v2_1_1`)**
   distributed in this repository.

The frozen master protocol uses the historical phrase “setup-failed v2.1”.
The setup issue applied to Meta-IFD. The other five pairs completed under
v2.1, as recorded in the [execution audit](results/matched/audit_summary.json).
We preserve the original configuration files and code cells. Notebook metadata
and explanatory Markdown may differ from the review snapshot. The manifest
records the current file hashes.

## Why commit `74f4313` failed hash checks

During double-blind anonymization, protocol ID prefixes were renamed from
`"group23-rq1-"` to `"anonymous-matched-"` inside
`configs/matched_master_protocol.json`, `configs/matched_*_protocol.json`, and
the embedded `CONFIG` literals of the six matched notebooks (and similarly
renamed in `exact_edge_random_forest_ablation.ipynb` and
`source_feature_overlap_audit.ipynb`). Recomputing SHA-256 over the JSON with
the original prefix restores all six `v2.1.1` hashes and the `v2.1.1` master
hash byte-for-byte. No model, split, seed, feature, threshold, or statistical
inference rule changed.

## 1. Master protocol SHA-256

| Identifier | SHA-256 |
|---|---|
| Historical executed `v2.1` master (5 non-Meta-IFD pairs) | `3e63674a98e052d1770851009078adf4e2ae192a47dc9c72b84c987d202aa17c` |
| Archived pre-anonymization `v2.1.1` master (Meta-IFD & embedded in public `CONFIG["master_protocol_sha256"]`) | `3c50b13557fc897d71787171b2a98be31b8784de4be6fbfa6932ab063ebd1145` |
| Public `configs/matched_master_protocol.json` file (LF bytes) | `4160c945aee6040125c50f1db4f49c70151b3089419079cc835f9fafbc006aef` |
| Processed `data.pt` input (HEIG-Phish) | `8cc653bb389ea1a316f72c3893d0487ab09321552ae022ceaa89cd2499f690e8` |

## 2. Six matched model pairs — Protocol and Code SHA-256

### Public post-anonymization `v2.1.1` (`UFE_AUDIT_PROFILE=public_v2_1_1`, default)

| Model | `protocol_sha256` (matches `configs/` & notebook) | `code_sha256` |
|---|---|---|
| `logistic_regression` | `906537948202e4d48c95faa86e357c4b9cd98cb49aaa09e1075fea67bc1f50e9` | `1dce6a3175686872af445287ce6d4c1c49f571611185045aa4c9e00541065156` |
| `random_forest` | `c6f6363d1cd2bb94f3695abd2c201248af231f94faeb86bf7001fa276e198298` | `5bb6c36f19dc62d76a4346c67e17025072f00d24af9085a694708eb4b21282f6` |
| `lightgbm` | `63ae70b0c8ec7bb820466834e15c81036775e2ff245d35aba102244ae3e794ec` | `930ad5b2991d4e1903157dafeff1c1e8e050062f45d7b2327120ebaa2afc7cd6` |
| `gat` | `fa8b7f24109428d0b9f9f7dae3f1d6ad0022a2fe81e3ec25ec2fbb585f8b6436` | `f946857d8e064e7d282ed95c628a325463ad29befdb0b4722bd5a84bee90fafb` |
| `graphsage` | `057424f8a2a9090f3a42cc5580a7d8773a209f340740ccfbc9fd4a710f9a834e` | `c8d359724ae0e4433e46dfc080088b130969699c1d22aab66314ed9f88a93290` |
| `metaifd` | `55944bae593eb665b3e6dc2dcafa9ebc3a42a3c06c07cddf82ba0091e6e78dfe` | `a0901dba85138cfacf0d6fef20fdcb23152bc32b32bf219bb03286e7c419dcb7` |

### Historical executed runs (`UFE_AUDIT_PROFILE=historical_executed`)

| Model | Executed version | `protocol_sha256` | `code_sha256` |
|---|---|---|---|
| `logistic_regression` | `v2.1` | `1c65249b281a420cf8b30daf879d55df1b46c1978d8b555c27d92c587051f283` | `a269f8fae98b199afb2ac02e92e3f57d0b2e4bd387e55019e1470072b401fbf9` |
| `random_forest` | `v2.1` | `20b09748acf06f7f2fa40dfe1e430ecc05dacb09a5ecb2f766c76f400d449b91` | `479bb30e31b8ec6a2c55f0e832fff28bb09e47b6cf39e61184efb892eb945797` |
| `lightgbm` | `v2.1` | `7057586e881040beefec1b085f291a564beaa0c0c136ad5ced58c6e8ee263313` | `ba73bdfb00646e34551bbdca3384b742fdc773bcb9f9be4403f6dd5ee82d82c1` |
| `gat` | `v2.1` | `c6bb345a2172c13ba94bb7c08d00a5508bbd315d1da3c60783b7bea5f9967664` | `0f0235fab99545d2781d2b24f3659218c5d3c2b297e44875a6de61b060c41637` |
| `graphsage` | `v2.1` | `dff7bbb3f96f616cabdcfdaeaa1a91dbf34f6401b38695ca4d5377fd2c83e343` | `91b0b511103e93fe2339fddabbacf86c18534e637d510676334f226be6d82437` |
| `metaifd` | `v2.1.1` | `6c4a8f4b70b8b11ee86016b5116b0a2a2a391ba60a705986cb5c9623774f41ca` | `a0901dba85138cfacf0d6fef20fdcb23152bc32b32bf219bb03286e7c419dcb7` |

### Archived pre-anonymization `v2.1.1` reference (commit `74f4313` legacy)

| Model | Pre-anonymization `v2.1.1` `protocol_sha256` |
|---|---|
| `logistic_regression` | `df53fb0710ea96cd8d3df9e6f8d5a675ca74ca804daabce811901cad553a4651` |
| `random_forest` | `9627e2dbd9fa911fe5bb72e0782f5a2e22a328bbc5b5bcfae95a48207863e29d` |
| `lightgbm` | `08ed7a1b3001db6dabebb5b6d094f5c577245d77f7ab01e4df183c5e249a662f` |
| `gat` | `6490d2c83e63fee05a4a619c2a3705973d4fdfab70f549e155cc5896ff1d542e` |
| `graphsage` | `79736bc8387da504acd46f32a146933a28e7a5afb1b0f6515e7d5f6170754baa` |
| `metaifd` | `6c4a8f4b70b8b11ee86016b5116b0a2a2a391ba60a705986cb5c9623774f41ca` |

Note on `CODE_SHA256`: the embedded `CODE_SHA256` string is a generator-written
identifier computed prior to double-blind anonymization (replacing the constant
with `__CODE_SHA256__`). It is preserved verbatim for traceability and is not a
raw byte hash of the sanitized `.ipynb` file.

## 3. Standalone ablation and overlap audit hashes

| Notebook | Post-anonymization `PROTOCOL_SHA256` (active) | Archived pre-anonymization hash |
|---|---|---|
| `exact_edge_random_forest_ablation_v4_10splits.ipynb` (`v4`, 10 splits) | `e6dde0d168743651c5e5bf0905fe7a69c47cb145352b7f400dd36a42429ba3b8` | `0af851c0e3e4d92ac22610988647c951dfae05e9ae366e11a489b62831031e6d` |
| `exact_edge_random_forest_ablation.ipynb` (`v5`, 20 splits) | `0bd494cd3e5dfda7749d727692881641df8e5b79668d1c9a1526a502811052bd` | `1b3ace2c6d4f79c1b02fafa5be429fc137b1490999448254b0c7194dafa32b56` |
| `source_feature_overlap_audit.ipynb` (`v1.1`, 2,210 train+val) | `4e8d07b115bf2e754ee684f66fd9974622736f5a3af1412961be9ce65eb57225` | `bbb4bb8359a438a90e5b74ec95fefbf4cbf09001fe8d602a5bf01fc713a4e42c` |

## 4. Paper table and figure mapping

| Manuscript element | Artifact file(s) | Protocol / Scope |
|---|---|---|
| Table 1 (graph statistics) | [HEIG-Phish data and verification](DATA.md) | Processed graph from Meta-IFD |
| Table 2 (released split) | `results/released_split_reference/paper_vs_reproduced.csv` | Development-used split `1657/553/553` |
| Table 3 (6 matched pairs) | `results/matched/primary_metrics.csv`, `compact_inference.csv`, `paired_comparisons.csv`, `audit_summary.json` | 20 partitions (`2001--2020`), sampled UFE (`v2.1` x5 + `v2.1.1` Meta-IFD) |
| Table 4 | [Tabular ablations](results/post_review/tabular/) | Fixed settings, original cohort |
| Table 5 | [Six paired comparisons](results/post_review/holm6_sensitivity.csv) | Filtered targets, sampled UFE, Holm-6 |
| Fig. 1 | `code/figures/fig1_framework.drawio` | Editable diagram and corresponding PDF in `figures/` |
| Fig. 2 | `code/figures/fig2_ufe_construction.drawio` | Editable diagram and corresponding PDF in `figures/` |
| Fig. 3 | `code/figures/fig3_matched_effects.py`, `code/figures/data/fig3_matched_effects.csv` | 20 partitions, sampled UFE |
| Fig. 4 | `code/experiments/exact_edge_random_forest_ablation_v4_10splits.ipynb`, `configs/exact_edge_rf_ablation_v4_protocol.json`, `code/figures/fig4_ablation.py`, `code/figures/data/fig4a_ablation_configs.csv`, `fig4b_paired_comparisons.csv` | Primary **10-partition** exact-edge RF ablation (`v4`, seeds `101..1010`) |
| Supplementary RF robustness | `code/experiments/exact_edge_random_forest_ablation.ipynb`, `results/ablation/` | Supplementary **20-partition** exact-edge RF ablation (`v5`, seeds `2001..2020`) |
| Supplementary Fig. S1 | `code/figures/figS1_source_overlap.py`, `results/source_overlap/` | Post-hoc 2,210 train+val accounts (`v1.1`, test excluded) |

## 5. Runtime environment observations

Complete `pip freeze` exports were not archived for the six historical Kaggle
runs, so `requirements.txt` intentionally omits unverified pins. Documented
observations in project records are:

- **Upstream Meta-IFD README reference:** PyTorch `2.1.1`, PyG `2.4.0`.
- **Recorded Kaggle compatibility note (Meta-IFD reproduction sheet):** Python
  `3.12`, PyTorch `2.10` / CUDA `12.8` / PyG `2.8` (compatibility environment;
  not verified as identical across all six historical sessions).
- **Platform note:** the six matched notebooks import `pyg_lib`, whose
  prebuilt wheels target Linux/WSL2/Kaggle rather than native Windows.
- **Figure regeneration dry-run (Stage 4b verification):** verified on Python
  `3.14.7` (Windows) with `matplotlib 3.11.2`, `numpy 2.5.3`, `pandas 3.0.6`,
  `fontTools 4.66.0` (0 layout audit issues across all 5 scripts).
- **End-to-end aggregator verification scope:** `historical_executed` mode was
  verified on all six archived `modelsV2` execution packages (120
  `score_cube.npz`, 663,600 predictions, `max_h1_diff = 0.0`,
  `max_h2_diff = 0.0` vs `results/matched/audit_summary.json`). Default
  `public_v2_1_1` mode was verified via a **public-protocol compatibility test
  using archived prediction fixtures** (not a fresh six-model retraining).

## Post-review results

The study uses two distinct RF designs. The exact-edge analysis in Figure 4
tunes RF on validation data. Tables 4 and 5 retain the primary settings,
including 100 trees and maximum depth 10 for RF. The later runs neither
replace Table 3 nor change its original protocol.

Paths below are relative to [`results/post_review/`](results/post_review/).

| Evidence | Inputs | Interpretation |
|---|---|---|
| Table 4(a) | `tabular/<model>/variant_summary.csv`, `contrasts_summary.csv` | Original cohort. Base, sampled and exact Macro-F1 means. Report the exact minus sampled difference with a marginal 95% interval. |
| Table 4(b) | `tabular/<model>/contrasts_summary.csv` | Original cohort, sampled mode. Four superiority comparisons per Holm family. The shuffled control uses TOST with a 90% interval and a ±0.5 pp margin. |
| Table 5, original changes | [Table 3 comparison file](results/matched/paired_comparisons.csv) | Multiply each unrounded primary mean difference by 100. |
| Table 5, filtered pairs | `sensitivity_per_split.csv`, `holm6_sensitivity.csv`, `analysis_scope.json` | 20 differences per pair. Holm correction over all six sampled pairs. |
| Individual graph jobs | `gnn/<model>/protocol.json`, `final_summary.json`, `v2_20split_per_split.csv` | Each job reports its own raw comparison. The flag `global_holm_pending` describes the job before the six-pair adjustment. |
| Individual CPU jobs | `tabular/<model>/protocol.json`, `run_summary.json`, `environment.json`, `per_split_metrics.csv` | Two cohorts per job, nine variants, five seeds, 20 partitions. One exported row per variant and partition after averaging seeds. |

### What the checks reproduce

The partition metrics are fractions. Summary columns ending in `_pct` are
percentages and differences are percentage points (pp). Compute paired
changes before rounding. Each partition contributes once. The corrected
standard error is the sample SD of the 20 differences multiplied by
`sqrt(1/20 + mean(n_test/n_train))`. The two-sided 95% intervals use 19
degrees of freedom. Table 5 requires a mean change of at least 0.5 pp, a
positive lower bound and a Holm-adjusted p-value below 0.05.

Each tabular cohort has 12 contrast rows. Eight report superiority tests,
two report shuffled controls and two express the same descriptive bridge
between exact and sampled UFE (directly or after subtracting the common
baseline). The bridge rows are algebraically equivalent. An inconclusive
equivalence test does not demonstrate a nonzero change.

The combined sensitivity file retains only the model, partition, variant,
Macro-F1 and FPR from the audit of the six private runs. The checker
cross-checks the graph Macro-F1 and sample sizes with the three original
split summaries. Graph FPRs come from the aggregate audit. Verification
starts at the level of partition means. Recomputing them from node scores
would require a private run. The scripts use the released partition IDs and
do not assert bitwise repeatability of fresh neighborhood samples.

### Source identity and environment

The three independent tabular exports contained the same ten Python files,
`requirements-linux.txt` and `versions.json`. [The source directory](code/post_review/tabular/source/)
preserves their bytes, including the placement of `log1p` after exact
aggregation in `ufe/prepare.py`. The shared [code hash list](results/post_review/tabular/code_hashes.json)
matches the `code_sha256` in all three protocols. Each protocol records its
own feature hash. Within a job, variants share the same source rows and
sampled features wherever applicable. Samples can differ between jobs.

The CPU exports used Python 3.12.3 on Linux x86-64. The Linux requirements
file pins the versions checked in preflight. A local Windows Python 3.12
environment with matching packages passed imports and preflight. We did
not test installation of the Linux wheel file on native Windows.
The GPU notebooks use the clean source cells that match the executed
notebooks after trimming outer whitespace. Their `code_sha256` values are
internal protocol identifiers. Use [MANIFEST.sha256](MANIFEST.sha256)
for the actual bytes of each notebook. Archive and omitted-file hashes
are retained for traceability. Raw graphs, checkpoints, caches, prediction
arrays and private archives are excluded.
