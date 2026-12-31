# Data and external-code requirements

## HEIG-Phish

Obtain the processed HEIG-Phish graph from the official Meta-IFD release:

[Meta-IFD source and dataset instructions](https://github.com/GISec-Team/Meta-IFD/tree/439c6daa936f67f19486be76642e690a2153d0c5#datasets). Follow the dataset link under **Datasets** for the processed PyG graph. Check the digest below before loading the file.

Expected location in the released layout:

`Phish/processed/data.pt`

Required SHA-256:

`8cc653bb389ea1a316f72c3893d0487ab09321552ae022ceaa89cd2499f690e8`

The study evaluates binary classification of the 2,763 labeled externally owned
accounts (EOAs): 1,206 phishing and 1,557 normal. These correspond to 2,762
distinct addresses because one address appears twice in the released label list
with conflicting labels. The primary analysis retains both rows for
comparability with the source benchmark. The sensitivity runs reconstruct each partition first, then
exclude target IDs 611 and 1206 from training, validation and test before
sampling. The nodes remain available as graph context. See the
[post-review instructions](README.md#post-review-experiments-tables-4-and-5).

The processed graph contains no timestamp or block-number
field, so the evaluation is static and transductive rather than temporal.

Do not commit `data.pt` to this repository. The file is large and belongs to
the external dataset release.

## Meta-IFD source code and pretrained checkpoint

Use the source tree linked above. Preserve line endings when extracting it.
Both Meta-IFD experiments require the official Meta-IFD source tree
and pretrained IC-VAE checkpoint. The primary and sensitivity notebooks check exact SHA-256
digests on the four files in `EXPECTED_SOURCE_SHA256`:

| File | Required SHA-256 | Verified by `EXPECTED_SOURCE_SHA256` |
|---|---|---|
| `model.py` | `86fcd312eb004500afe72eea6a151189224d9d289f930f34819f974ca3970e3e` | Yes |
| `run.py` | `0cf5488678c04809c4f69c4f6779039b3b85cadea3f952da50a44181f59539f8` | Yes |
| `attention_conv.py` | `0080935c16553a59b498c275c1decab96c5d5569a0194f8435cae6ef4db44c1e` | Yes |
| `pretrain_model/icvae_Phish.pkl` | `536c13bc765039c7e1d0fa5ec168e9bfbe47ad92aebd156ccc73de6d194d0bf8` | Yes |
| `icvae.py` | `13620f0a6777365e99d04885e80e609fe6f46f35fe1230fb65f64ef1b83e0b83` | Required at runtime, verify manually |

**Important runtime dependency (`icvae.py`):** keep `icvae.py` alongside
`model.py`, `run.py`, and `attention_conv.py` in the same Meta-IFD source
directory. `matched_metaifd.ipynb` creates a compatibility shim `rcvae.py`
(`from icvae import ICVAE, Encoder, Decoder; RCVAE = ICVAE`) to unpickle
`pretrain_model/icvae_Phish.pkl` and also copies/imports `icvae` from that
directory.

Place the official source tree where the notebook can discover it (default
`/kaggle/input`), or adapt only the input-location cell without changing seeds,
configurations, or the evaluation protocol.

## Files intentionally omitted

- raw and processed blockchain archives;
- trained model checkpoints and sampled-batch caches;
- node-level prediction exports;
- temporary notebook outputs and local machine paths.

Compact aggregate CSV and JSON results are included under `results/` and
`code/figures/data/`.
