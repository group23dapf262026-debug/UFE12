"""Deterministic split generation and conflicting-duplicate cohort filtering."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.model_selection import train_test_split

from .data import CONFLICTING_DUPLICATE_IDS, EXPECTED_LABELED, EXPECTED_ORIGINAL_COUNTS

RESPLIT_SEEDS = list(range(2001, 2021))
MODEL_SEEDS = [12, 13, 14, 15, 16]
COHORTS = ("original", "exclude_conflicting_duplicate")


def sampler_seeds_for_split(split_seed: int) -> Dict[str, int]:
    return {
        "train": split_seed * 10 + 1,
        "validation": split_seed * 10 + 2,
        "test": split_seed * 10 + 3,
    }


def shuffle_seeds_for_split(split_seed: int) -> Dict[str, int]:
    return {
        "train": split_seed * 1000 + 17,
        "validation": split_seed * 1000 + 29,
        "test": split_seed * 1000 + 43,
    }


def make_stratified_split(
    labeled_ids: np.ndarray, labeled_y: np.ndarray, split_seed: int
) -> Dict[str, np.ndarray]:
    """Reproduce the exact two-step 60/20/20 stratified split from the matched notebooks."""
    labeled_ids = np.asarray(labeled_ids, dtype=np.int64)
    labeled_y = np.asarray(labeled_y, dtype=np.int64)
    pos = np.arange(len(labeled_ids))
    trainval_pos, test_pos = train_test_split(
        pos, test_size=0.20, random_state=split_seed, stratify=labeled_y
    )
    train_pos, val_pos = train_test_split(
        trainval_pos, test_size=0.25, random_state=split_seed, stratify=labeled_y[trainval_pos]
    )
    split_dict = {
        "train": labeled_ids[train_pos].copy(),
        "validation": labeled_ids[val_pos].copy(),
        "test": labeled_ids[test_pos].copy(),
    }
    for name, expected in EXPECTED_ORIGINAL_COUNTS.items():
        assert len(split_dict[name]) == expected, (name, len(split_dict[name]), expected)
    return split_dict


def apply_cohort(split_dict: Dict[str, np.ndarray], cohort: str) -> Dict[str, np.ndarray]:
    """Return subset node IDs for 'original' or 'exclude_conflicting_duplicate'."""
    if cohort == "original":
        out = {k: np.asarray(v, dtype=np.int64).copy() for k, v in split_dict.items()}
        expected_total = EXPECTED_LABELED
    elif cohort == "exclude_conflicting_duplicate":
        excluded = np.asarray(CONFLICTING_DUPLICATE_IDS, dtype=np.int64)
        out = {
            k: np.asarray(v, dtype=np.int64)[~np.isin(v, excluded)].copy()
            for k, v in split_dict.items()
        }
        expected_total = EXPECTED_LABELED - len(CONFLICTING_DUPLICATE_IDS)
        for name, arr in out.items():
            assert not np.isin(excluded, arr).any(), f"Excluded ID remained in {name}"
    else:
        raise ValueError(f"Unknown cohort: {cohort}")

    # Verify pairwise disjointness and exact total node count.
    tr, va, te = set(out["train"].tolist()), set(out["validation"].tolist()), set(out["test"].tolist())
    assert not (tr & va) and not (tr & te) and not (va & te), "Subsets overlap!"
    assert len(tr) + len(va) + len(te) == expected_total, (
        len(tr) + len(va) + len(te),
        expected_total,
    )
    return out


def split_to_masks(num_eoa: int, split_dict: Dict[str, np.ndarray]):
    import torch

    masks = {}
    for name, node_ids in split_dict.items():
        mask = torch.zeros(num_eoa, dtype=torch.bool)
        mask[torch.from_numpy(np.asarray(node_ids, dtype=np.int64))] = True
        masks[name] = mask
    return masks
