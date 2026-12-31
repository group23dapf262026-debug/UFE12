# UFE12 · Ethereum phishing detection with the Unlabeled Feature Extension

This repository accompanies *Beyond Node Attributes: A Controlled Evaluation and Ablation of Local Interaction Statistics for Ethereum Phishing Detection* (AMI 2027).

The Unlabeled Feature Extension (UFE) adds 12 local interaction statistics to the 14 account attributes in HEIG-Phish.
Across 20 partitions of the same static graph, mean test Macro-F1 improved by
1.02 to 9.08 percentage points across six models. The largest gain, for GAT,
may partly reflect a weaker baseline. These results do not establish temporal
or cross-dataset generalization.

Download the [camera-ready release](https://github.com/group23dapf262026-debug/UFE12/releases/tag/v1.0.0-camera-ready) at commit [`18d46cd`](https://github.com/group23dapf262026-debug/UFE12/tree/18d46cd056b0e72727bc58df2642111f258f4882). The release keeps the original files published before the repository was renamed UFE12. The [review snapshot](https://github.com/group23dapf262026-debug/UFE12/tree/74f4313f9a735324961d57ccd48f0509d2b9ef7e) preserves the original double-blind release.

| Goal | Start here |
|---|---|
| Check Tables 4 and 5 without the graph or a GPU | [Quick start](#quick-start) |
| Train LR, RF and LightGBM for Tables 4 and 5 | [Python package and isolated CPU jobs](#train-the-tabular-models-on-cpu) |
| Train the three GNN pairs for Table 5 | [Kaggle notebooks](#train-the-three-graph-pairs-on-kaggle) |
| Reproduce Table 3 and Figure 3 | [Original paired experiments](#main-matched-evaluation-table-3-figure-3) |
| Trace a table or figure to its inputs | [Provenance](PROVENANCE.md#4-paper-table-and-figure-mapping) |

## Framework overview

![Paired evaluation of Baseline and Plus models on HEIG-Phish](assets/fig1_preview.png)

On each partition, we train *Baseline* (14 source attributes) and *Plus* (source attributes plus the 12 label-free UFE statistics) separately under matched partitions, sampled neighborhoods, random seeds, hyperparameters, and decision thresholds. Integration matches each model family: tabular classifiers concatenate `[X || U]` (26-D); GAT and GraphSAGE concatenate a 32-D source branch with a 16-D UFE branch (48-D); and Meta-IFD appends UFE to each 14-D view (26-D per view).

## Main results

![Paired changes in Macro-F1 and false-positive rates for six HEIG-Phish models](assets/fig3_preview.png)

Across 20 predetermined stratified partitions of HEIG-Phish, UFE increased mean test Macro-F1 by 1.02 to 9.08 percentage points, improved all six models on every partition (20/20), and reduced mean false-positive rates for every model. After excluding both records of the conflicting-label address, all six gains remained statistically significant after Holm-6 correction (20/20 wins for five models; 19/20 for Meta-IFD). See the [Table 3 estimates](results/matched/paired_comparisons.csv) and [Table 5 sensitivity results](results/post_review/holm6_sensitivity.csv).

The six primary notebooks retain their original executable cells. Markdown and notebook metadata have been updated for clarity.

## Quick start

Run from the repository root with Python 3.12 in a fresh environment.
The check needs neither a GPU nor the graph.

```bash
python -m pip install numpy==1.26.4 scipy==1.17.1
python -B code/post_review/verify_results.py
```

Expect 54 variant means, 72 contrasts and 120 paired partition results.

To verify file integrity across the repository:

```bash
sha256sum -c MANIFEST.sha256
```

## Repository structure

- `assets/`: README preview images (`fig1_preview.png`, `fig3_preview.png`) and
  archived figure fonts (`assets/fonts/`, identical to `code/figures/fonts/`).
- `code/experiments/`: six matched Baseline--Plus notebooks (`.ipynb`),
  `matched_aggregate_audit.ipynb`, the primary 10-partition exact-edge Random
  Forest ablation notebook (`exact_edge_random_forest_ablation_v4_10splits.ipynb`,
  protocol `v4`, Figure 4), the supplementary 20-partition exact-edge Random
  Forest ablation notebook (`exact_edge_random_forest_ablation.ipynb`, protocol
  `v5`), and the train+validation source-feature overlap audit
  (`source_feature_overlap_audit.ipynb`, protocol `v1.1`).
- `code/post_review/` and `results/post_review/` contain the supplementary
  code, model protocols, environment records and aggregate tables.
- `code/figures/` contains editable diagrams (`.drawio`), Python scripts,
  figure source data (`data/`), and
  bundled TeX Gyre Termes fonts (`fonts/`).
- `configs/`: frozen JSON protocols for the six matched model families, the
  master protocol (public post-anonymization `v2.1.1`), and the primary RF
  ablation (`exact_edge_rf_ablation_v4_protocol.json`, `v4`).
- `results/matched/`: 20-partition metrics, paired comparisons, and the
  independent mixed-provenance audit summary (`audit_summary.json`).
- `results/ablation/`: supplementary **20-partition** exact-edge RF robustness
  check (`v5`). Note that **Figure 4** in the paper plots the primary
  **10-partition** exact-edge RF ablation (`v4`), whose CSV inputs live in
  `code/figures/data/fig4a_ablation_configs.csv` and
  `code/figures/data/fig4b_paired_comparisons.csv`.
- `results/released_split_reference/`: descriptive results on the original
  development-used released split (Table 2).
- `results/source_overlap/`: post-hoc train+validation source-feature overlap
  audit (2,210 accounts, Supplementary Fig. S1).
- `figures/`: vector PDFs used in the manuscript and supplement.
- `PROVENANCE.md`: complete hash provenance table (historical executed `v2.1` +
  `v2.1.1`, archived pre-anonymization `v2.1.1`, and public post-anonymization
  `v2.1.1`), artifact-to-paper mapping, and environment notes.
- `THIRD_PARTY_LICENSES.md`: TeX Gyre Termes (GUST Font License 1.0) and
  external Meta-IFD / HEIG-Phish attribution.

Large datasets, trained checkpoints, sampled-batch caches, and node-level
prediction exports are not redistributed. See `DATA.md` for required external
inputs and SHA-256 digests.

## Post-review experiments (Tables 4 and 5)

Use the [verification commands](#quick-start) above.
The checker operates on published partition means. It does not train models or access individual predictions.

The checker reconstructs the tabular means and contrasts, then verifies
the six paired changes, corrected intervals, win counts, FPRs and Holm
decisions in Table 5. See [the paper mapping](PROVENANCE.md#post-review-results)
for the input files, units and limits of these checks. To run the regression
tests, install `pytest` and run
`python -B -m pytest -q -p no:cacheprovider code/post_review/test_post_review.py`.

### Train the tabular models on CPU

The three jobs use the same archived Python package in
[`code/post_review/tabular/source/`](code/post_review/tabular/source/).
Use a separate environment from the historical and GPU notebooks. The
installation file targets **CPython 3.12 on Linux x86-64** (including a
matching WSL2 installation). It contains Linux wheels for PyTorch and PyG.
The runner verifies all 12 source files against the exported hashes. Its
preflight checks all 13 distribution versions in `versions.json`, CPU-only
PyTorch 2.5.0, PyG 2.8.1 and the native extensions. A CUDA build fails the
check even if no GPU is in use. Keep Python assertions enabled.

```bash
python3.12 -m venv .venv-post
source .venv-post/bin/activate
python -m pip install -r code/post_review/tabular/source/requirements-linux.txt
python -B code/post_review/run_tabular.py --check-env
```

Set `HEIG_GRAPH` to the verified [HEIG-Phish file](DATA.md). Choose an
output directory outside the checkout. For example, with the repository
and dataset in adjacent directories, run

```bash
export HEIG_GRAPH="../Phish/processed/data.pt"
python -B code/post_review/run_tabular.py --graph "$HEIG_GRAPH" --output ../ufe-private
```

To run just one model, append `--model lr`, `--model lightgbm` or
`--model rf`. The default launches three separate processes, as in the
reported experiments. Each gets a new directory containing the original
source, a local `results/` tree and a private ZIP. This isolates reruns
because the original `run_study.py` requires a fresh sibling `results/`
directory. Keep all run directories private. They contain sampled features
and per-record predictions. Only aggregate files are published here.

For each model the job fits nine variants with five seeds on 20 partitions
for each of two cohorts (1,800 fits). Validation results are recorded with
fixed settings. All 45 fits for a given model, cohort and partition are
frozen before scoring the test records. Table 4 uses the original cohort.
Table 5 uses the filtered cohort and the sampled full UFE comparison.

### Train the three graph pairs on Kaggle

1. Import one clean notebook from [`code/post_review/gnn/`](code/post_review/gnn/)
   per job. Enable a CUDA GPU and Internet access for missing dependencies.
2. Attach exactly one graph at a path ending in `Phish/processed/data.pt`.
   For Meta-IFD, also attach the [source and pretrained ICVAE files](DATA.md).
3. Run all cells. Keep each output archive private. Compare the aggregate
   `v2_20split_per_split.csv` and `final_summary.json` against the corresponding
   directory in [`results/post_review/gnn/`](results/post_review/gnn/).

All six pairs start from the original stratified partitions (2001–2020).
The sensitivity analysis removes IDs 611 and 1206 from supervised targets
before neighborhood sampling. The two nodes can still provide graph
context. The resulting 2,761 supervised addresses test sensitivity to the
conflict on the same static graph. This analysis does not test future data
or another dataset.

## Main matched evaluation (Table 3, Figure 3)

The six matched notebooks evaluate the same 20 predetermined stratified
partitions (seeds `2001--2020`, five model seeds `12--16` each) with sampled
two-hop neighborhoods (fanout `[100, 100]`, batch size `512`) and threshold
`0.5`.

- **Historical executed runs (Table 3):** five non-Meta-IFD pairs ran under
  protocol `v2.1` (master `3e63674a...`), and Meta-IFD ran under `v2.1.1`
  (master `3c50b135...`), which added flat `CONFIG` aliases required by the
  unchanged Meta-IFD training code without altering any substantive setting.
- **Public notebooks in this repository:** all six matched notebooks use the
  unified post-anonymization `v2.1.1` protocol.

Run the six notebooks independently (input default `/kaggle/input`, output
default `/kaggle/working`):

1. `code/experiments/matched_logistic_regression.ipynb`
2. `code/experiments/matched_random_forest.ipynb`
3. `code/experiments/matched_lightgbm.ipynb`
4. `code/experiments/matched_gat.ipynb`
5. `code/experiments/matched_graphsage.ipynb`
6. `code/experiments/matched_metaifd.ipynb`

Then run `code/experiments/matched_aggregate_audit.ipynb`. It recomputes the
canonical SHA-256 of each embedded `protocol` and checks it against
`protocol.json`, enforces strict per-model `master_protocol_sha256`,
`protocol_sha256`, `code_sha256`, `source_data_sha256`, `split_key`, and
`score_cube_sha256` checks, verifies exact test-ID and label equality across
all six models on all 20 splits, and uses `rtol=0.0, atol=1e-12` for all metric
assertions. It supports two explicit profiles via environment variables:

| Env var | Default | Purpose |
|---|---|---|
| `UFE_AUDIT_PROFILE` | `public_v2_1_1` | `public_v2_1_1` verifies fresh outputs of the six public notebooks in this repo; `historical_executed` verifies the archived mixed `v2.1` + `v2.1.1` outputs that produced Table 3. |
| `UFE_INPUT_ROOT` | `/kaggle/input` | Root directory searched recursively for `final_summary.json`. |
| `UFE_OUTPUT_DIR` | `/kaggle/working/matched_v2_1_1_20split_final_aggregation` | Output directory (must not already exist). |

The six pre-anonymization `v2.1.1` per-model `protocol_sha256` values from
commit `74f4313` are retained in `ARCHIVED_PRE_ANONYMIZATION_V2_1_1_HASHES`
and `PROVENANCE.md` as read-only provenance records and are no longer matched
against post-anonymization runs. By contrast, `public_v2_1_1` still actively
verifies the pre-anonymization `v2.1.1` `master_protocol_sha256`
(`3c50b135...`) and per-model `CODE_SHA256` identifiers that remain embedded
in the six public notebooks (see `PROVENANCE.md` for all three hash sets).

## Ablation and overlap audits

- **Primary 10-partition exact-edge RF ablation (Figure 4, `v4`):**
  notebook `code/experiments/exact_edge_random_forest_ablation_v4_10splits.ipynb`,
  protocol `configs/exact_edge_rf_ablation_v4_protocol.json`, and summary CSVs
  used to draw Figure 4 in `code/figures/data/fig4a_ablation_configs.csv` and
  `code/figures/data/fig4b_paired_comparisons.csv`. Its self-hash constant
  `PROTOCOL_SHA256` matches the embedded post-anonymization JSON
  (`e6dde0d1...`), with the archived pre-anonymization hash (`0af851c0...`)
  retained as `ARCHIVED_PRE_ANONYMIZATION_PROTOCOL_SHA256`.
- **Supplementary 20-partition exact-edge RF ablation (`v5`):**
  `code/experiments/exact_edge_random_forest_ablation.ipynb` and
  `results/ablation/`. Its self-hash constant `PROTOCOL_SHA256` matches the
  embedded post-anonymization JSON (`0bd494cd...`), with the pre-anonymization
  value (`1b3ace2c...`) kept as `ARCHIVED_PRE_ANONYMIZATION_PROTOCOL_SHA256`.
- **Post-hoc source-feature overlap audit (Figure S1, `v1.1`):**
  `code/experiments/source_feature_overlap_audit.ipynb` and
  `results/source_overlap/` (2,210 train+validation accounts only; test nodes
  excluded). Its self-hash constant `PROTOCOL_SHA256` matches the embedded
  post-anonymization text (`4e8d07b1...`), with the pre-anonymization value
  (`bbb4bb83...`) kept as `ARCHIVED_PRE_ANONYMIZATION_PROTOCOL_SHA256`.

## Figure regeneration

Figures 1 and 2 use the editable [framework](code/figures/fig1_framework.drawio)
and [UFE construction](code/figures/fig2_ufe_construction.drawio) diagrams.
The matching vector PDFs in [`figures/`](figures/) are the files used
in the paper. The earlier Python scripts for these two diagrams remain
available for the review snapshot. They generate the older layouts.

For Figures 3, 4 and S1, run from the repository root

```bash
FIG_OUT=tmp_figures python code/figures/fig3_matched_effects.py
FIG_OUT=tmp_figures python code/figures/fig4_ablation.py
FIG_OUT=tmp_figures python code/figures/figS1_source_overlap.py
```

On PowerShell, set `$env:FIG_OUT = "tmp_figures"` once and run the Python commands without the inline environment assignments.

The scripts read checked-in CSV/JSON files and bundled fonts under
`code/figures/fonts/`, do not refit models, and do not overwrite `figures/`. Figure 4 uses the same data and labels as the manuscript PDF, with minor differences in label placement and typography.

## Environment for the historical notebooks

`requirements.txt` lists package names without fabricated version pins because
complete `pip freeze` logs were not archived for all six historical Kaggle runs.
Known runtime observations are recorded in `PROVENANCE.md`.

### Running on Kaggle

1. Attach a dataset containing `Phish/processed/data.pt` (SHA-256 in
   `DATA.md`). For `matched_metaifd.ipynb`, also attach the official Meta-IFD
   source tree containing `model.py`, `run.py`, `attention_conv.py`,
   **`icvae.py`**, and `pretrain_model/icvae_Phish.pkl`.
2. A CUDA-enabled GPU is required for all three GNN notebooks (`matched_gat.ipynb`,
   `matched_graphsage.ipynb`, and `matched_metaifd.ipynb`): each enforces
   `assert torch.cuda.is_available()` and runs on a single GPU at `cuda:0`.
   Tabular notebooks (`matched_logistic_regression.ipynb`,
   `matched_random_forest.ipynb`, `matched_lightgbm.ipynb`) still require
   PyTorch Geometric / `pyg_lib` to materialize the matched sampled UFE batches.
3. Run each notebook from `/kaggle/input` -> `/kaggle/working`. Download or
   attach all six output directories (keeping `final_summary.json`,
   `protocol.json`, and all 20 `V2_split_*/` folders) when running
   `matched_aggregate_audit.ipynb`.

### Running on Linux / WSL2

The matched notebooks import `pyg_lib`, whose prebuilt wheels target
Linux/WSL2/Kaggle rather than native Windows. Install PyTorch first, then the
matching PyG native wheels (`pyg_lib`, `torch_scatter`, `torch_sparse`) and
`torch-geometric`, then the remaining dependencies, and verify imports. Use
**Python 3.10 or 3.11** and pin **`numpy<2`** because all six matched
notebooks call `.numpy()` and PyTorch 2.1 has known incompatibilities with
NumPy 2 (`https://github.com/pytorch/pytorch/issues/107302`). The sequence
below is a candidate **fresh-run** setup matching upstream Meta-IFD's
PyTorch/PyG reference (*not* fully end-to-end GPU-tested and *not* claimed to
be an exact archive of every historical Kaggle session; adjust `cu121` to match
your CUDA driver):

```bash
# Use Python 3.10 or 3.11
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# 1. Install PyTorch first (CUDA wheel matching your driver)
python -m pip install torch==2.1.1 --index-url https://download.pytorch.org/whl/cu121
# 2. Install matching PyG native extensions and torch-geometric
python -m pip install --only-binary=:all: pyg_lib torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.1.0+cu121.html
python -m pip install torch-geometric==2.4.0
# 3. Install remaining tabular, statistical, plotting, and notebook dependencies
python -m pip install "numpy<2" pandas scipy scikit-learn joblib lightgbm matplotlib fonttools jupyter
# 4. Verify imports and CUDA availability
python -c "import torch, torch_geometric, pyg_lib, torch_scatter, torch_sparse, lightgbm, sklearn, numpy; print('numpy:', numpy.__version__, 'torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'pyg:', torch_geometric.__version__)"
```

The six frozen training notebooks still read from `/kaggle/input` and write to
`/kaggle/working` by default; adjust only those input/output root paths if
running outside Kaggle. `matched_aggregate_audit.ipynb` accepts
`UFE_INPUT_ROOT`, `UFE_OUTPUT_DIR`, and `UFE_AUDIT_PROFILE` directly.

## Integrity check

From the repository root:

```bash
sha256sum -c MANIFEST.sha256
```

## Scope

The study evaluates stability under repeated partitions of one static,
transductive benchmark (HEIG-Phish). It does not establish temporal or
cross-dataset generalization. Risk scores are research outputs and are not
findings of wrongdoing.

## License

The [MIT License](LICENSE) covers the authors' original software and
associated software documentation, including original code in notebooks.
See [third-party notices](THIRD_PARTY_LICENSES.md) for the fonts, external
software, datasets and model weights. The manuscript and its publication
agreement are separate from this software license.

## Citation

If you use this repository, please cite:

```bibtex
@inproceedings{tran2027ufe,
  author    = {Tran, Thanh Dat and Duong, Duy Loi and Hoang, Duy Luu and Tran, Minh Huy and Le, Thu and Le, Nhat-Tung},
  title     = {Beyond Node Attributes: A Controlled Evaluation and Ablation of Local Interaction Statistics for Ethereum Phishing Detection},
  booktitle = {Proceedings of AMI 2027},
  year      = {2027},
  note      = {To appear, Paper \#197},
  url       = {https://github.com/group23dapf262026-debug/UFE12}
}
```
