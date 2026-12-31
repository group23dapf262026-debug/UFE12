# Third-Party Licenses and Attributions

The [MIT License](LICENSE) applies only to the authors' own software and
its associated documentation. Third-party code, datasets, weights and
fonts retain their respective terms. References to external projects and
commands that install packages do not relicense those resources.

## 1. Bundled Fonts (`code/figures/fonts/` and `assets/fonts/`)

- **Files:** `texgyretermes-regular.ttf`, `texgyretermes-bold.ttf`,
  `texgyretermes-italic.ttf`, `texgyretermes-bolditalic.ttf` (identical copies
  in both directories).
- **Font:** TeX Gyre Termes, Version 2.004.
- **Copyright (embedded TTF name table):**
  `Copyright 2006, 2009 for TeX Gyre extensions by B. Jackowski and J.M. Nowacki (on behalf of TeX users groups).`
  (Based on the URW++ Nimbus Roman No9 L base data.)
- **License:** GUST Font License (GFL) 1.0, legally equivalent to the LaTeX
  Project Public License (LPPL) version 1.3c or later:
  `http://tug.org/fonts/licenses/GUST-FONT-LICENSE.txt`
- **Modification notice:** per the comment in `code/figures/lncs.py`, these TTF
  files were converted from OTF (`otf2ttf.py`) for clean Type 42 embedding in
  vector PDF figures.

## 2. External Code and Dataset (Not Redistributed)

- **Meta-IFD & HEIG-Phish:**
  `https://github.com/GISec-Team/Meta-IFD`
  (Jin et al., *IEEE Transactions on Information Forensics and Security*, 2025,
  DOI `10.1109/TIFS.2024.3521611`). Neither the Meta-IFD source tree nor the
  HEIG-Phish graph (`data.pt`) nor the pretrained checkpoint (`icvae_Phish.pkl`)
  is redistributed in this repository; please consult the upstream repository
  for their terms of use.

## 3. Runtime dependencies and publication materials

The CPU experiments install the dependencies listed in
[requirements-linux.txt](code/post_review/tabular/source/requirements-linux.txt).
The graph notebooks import PyTorch, PyTorch Geometric and native extensions.
The repository distributes install instructions and version records. Obtain
the packages under their own licenses. The MIT grant concerns software,
independently of the paper's Springer CCIS Licence to Publish.
