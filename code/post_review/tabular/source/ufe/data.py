"""HEIG-Phish data loading, schema constants, and integrity helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Tuple

import numpy as np

SOURCE_DATA_SHA256 = "8cc653bb389ea1a316f72c3893d0487ab09321552ae022ceaa89cd2499f690e8"
FROZEN_EXACT_IDS_SHA256 = "7cdc6e0cc627180f505deed101ebc86ee8ac1916b623920bebf95cdf3cba4f53"
FROZEN_EXACT_FEATURES_SHA256 = "f035043c8f751761f4598139d36401acdbef40d518f1bd8bbf5c407046fbb826"
FROZEN_EXACT_LABELS_SHA256 = "42514cc5ca1f91c77497bfaa5a83a4e6e965e9d65c093cb726b56fc71e900054"

CONFLICTING_DUPLICATE_IDS: Tuple[int, int] = (611, 1206)
EXPECTED_LABELED = 2763
EXPECTED_POSITIVE = 1206
EXPECTED_NEGATIVE = 1557
EXPECTED_ORIGINAL_COUNTS = {"train": 1657, "validation": 553, "test": 553}

RELATION_TO_INDEX = {"call": 0, "trans": 1}
EDGE_STATS_DIM = 12

ORIGINAL_NAMES = [
    "bal_c", "V_inv_c", "V_return_c", "N_inv_c", "N_return_c",
    "V_meaninv_c", "V_meanreturn_c", "bal_t", "V_inv_t", "V_return_t",
    "N_inv_t", "N_return_t", "V_meaninv_t", "V_meanreturn_t",
]

# Exact implementation column order across all matched notebooks and RF v4/v5.
UFE_NAMES = [
    "call_in_rows", "call_out_rows", "call_in_count", "call_out_count",
    "call_in_sum", "call_out_sum", "trans_in_rows", "trans_out_rows",
    "trans_in_count", "trans_out_count", "trans_in_sum", "trans_out_sum",
]

TRANS_IN_SUM_UFE_INDEX = 10
TRANS_IN_SUM_COL = 14 + TRANS_IN_SUM_UFE_INDEX  # 24 in [X14, UFE12]
OTHER11_UFE_INDICES = [i for i in range(EDGE_STATS_DIM) if i != TRANS_IN_SUM_UFE_INDEX]


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(values: np.ndarray, dtype=None) -> str:
    arr = np.asarray(values, dtype=dtype) if dtype is not None else np.asarray(values)
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def load_heig_phish(data_path: str | Path, verify_sha256: bool = True):
    """Load HEIG-Phish HeteroData and validate basic schema invariants."""
    import gc
    import torch
    from torch_geometric.data import HeteroData

    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"HEIG-Phish graph not found: {path}")

    digest = sha256_file(path)
    if verify_sha256 and digest != SOURCE_DATA_SHA256:
        raise ValueError(f"Unexpected data.pt SHA-256: {digest} != {SOURCE_DATA_SHA256}")

    loaded = torch.load(path, map_location="cpu", weights_only=False)
    data = loaded[0] if isinstance(loaded, tuple) and len(loaded) == 2 else loaded
    del loaded
    gc.collect()

    assert isinstance(data, HeteroData), f"Expected HeteroData, got {type(data)}"
    assert set(data.node_types) == {"EOA", "CA"}, f"Unexpected node_types: {data.node_types}"
    assert data["EOA"].x.shape[1] == data["CA"].x.shape[1] == 14

    labeled_mask = (data["EOA"].y == 0) | (data["EOA"].y == 1)
    labeled_ids = torch.where(labeled_mask)[0].cpu().numpy().astype(np.int64)
    labeled_y = data["EOA"].y[labeled_mask].cpu().numpy().astype(np.int64)
    assert len(labeled_ids) == EXPECTED_LABELED
    assert int((labeled_y == 1).sum()) == EXPECTED_POSITIVE
    assert int((labeled_y == 0).sum()) == EXPECTED_NEGATIVE
    assert int(data["EOA"].y[CONFLICTING_DUPLICATE_IDS[0]]) == 1
    assert int(data["EOA"].y[CONFLICTING_DUPLICATE_IDS[1]]) == 0

    return data, labeled_ids, labeled_y, digest
