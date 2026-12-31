"""Sampled and exact-edge UFE feature extraction and ablation views."""

from __future__ import annotations

import random
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .data import (
    EDGE_STATS_DIM,
    OTHER11_UFE_INDICES,
    RELATION_TO_INDEX,
    TRANS_IN_SUM_UFE_INDEX,
)

FEATURE_VARIANTS = (
    "base14",
    "sampled_full_ufe",
    "sampled_trans_in_sum",
    "sampled_other11",
    "sampled_shuffled",
    "exact_full_ufe",
    "exact_trans_in_sum",
    "exact_other11",
    "exact_shuffled",
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_ufe_by_node_type(batch) -> Dict[str, torch.Tensor]:
    """Compute 12-D label-free UFE matching the historical matched notebooks exactly.

    Column order per relation (call then trans):
    (rows_in, rows_out, count_in, count_out, sum_in, sum_out).
    Per-edge sanitization (NaN/Inf -> 0, clamp negative -> 0) happens before summing,
    and log1p is applied after summing. Parallel edge records are retained.
    """
    result = {
        nt: batch[nt].x.new_zeros((batch[nt].num_nodes, EDGE_STATS_DIM))
        for nt in ("EOA", "CA")
        if nt in batch.node_types
    }
    for edge_type in batch.edge_types:
        source_type, relation, destination_type = edge_type
        if relation not in RELATION_TO_INDEX:
            raise ValueError(f"Unsupported relation: {relation}")
        store = batch[edge_type]
        if store.edge_index.numel() == 0:
            continue
        attributes = torch.nan_to_num(
            store.edge_attr[:, :2].to(dtype=batch[source_type].x.dtype),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp_min_(0.0)
        src, dst = store.edge_index[0], store.edge_index[1]
        ones = torch.ones(src.numel(), dtype=attributes.dtype, device=attributes.device)
        col = RELATION_TO_INDEX[relation] * 6
        result[destination_type][:, col + 0].index_add_(0, dst, ones)
        result[source_type][:, col + 1].index_add_(0, src, ones)
        result[destination_type][:, col + 2].index_add_(0, dst, attributes[:, 0])
        result[source_type][:, col + 3].index_add_(0, src, attributes[:, 0])
        result[destination_type][:, col + 4].index_add_(0, dst, attributes[:, 1])
        result[source_type][:, col + 5].index_add_(0, src, attributes[:, 1])
    return {nt: torch.log1p(v) for nt, v in result.items()}


def exact_sums(
    data, node_ids: np.ndarray, target_node_type: str = "EOA", chunk_size: int = 2_000_000
) -> torch.Tensor:
    """Pre-log float64 full-graph UFE matching exact_edge_random_forest_ablation.ipynb."""
    node_ids = np.asarray(node_ids, dtype=np.int64)
    target_store = data[target_node_type]
    lookup = torch.full((target_store.num_nodes,), -1, dtype=torch.long)
    lookup[torch.from_numpy(node_ids)] = torch.arange(len(node_ids), dtype=torch.long)
    result = torch.zeros((len(node_ids), EDGE_STATS_DIM), dtype=torch.float64)

    for edge_type in data.edge_types:
        source_type, relation, destination_type = edge_type
        if relation not in RELATION_TO_INDEX:
            raise ValueError(f"Unsupported relation: {relation}")
        store = data[edge_type]
        edge_count = int(store.edge_index.shape[1])
        column = RELATION_TO_INDEX[relation] * 6
        for start in range(0, edge_count, chunk_size):
            stop = min(start + chunk_size, edge_count)
            if destination_type == target_node_type:
                positions = lookup[store.edge_index[1, start:stop]]
                keep = positions >= 0
                if bool(keep.any()):
                    selected = positions[keep]
                    attributes = torch.nan_to_num(
                        store.edge_attr[start:stop, :2][keep].to(torch.float64),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    ).clamp_min_(0.0)
                    result[:, column + 0].index_add_(
                        0, selected, torch.ones(len(selected), dtype=torch.float64)
                    )
                    result[:, column + 2].index_add_(0, selected, attributes[:, 0])
                    result[:, column + 4].index_add_(0, selected, attributes[:, 1])
            if source_type == target_node_type:
                positions = lookup[store.edge_index[0, start:stop]]
                keep = positions >= 0
                if bool(keep.any()):
                    selected = positions[keep]
                    attributes = torch.nan_to_num(
                        store.edge_attr[start:stop, :2][keep].to(torch.float64),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    ).clamp_min_(0.0)
                    result[:, column + 1].index_add_(
                        0, selected, torch.ones(len(selected), dtype=torch.float64)
                    )
                    result[:, column + 3].index_add_(0, selected, attributes[:, 0])
                    result[:, column + 5].index_add_(0, selected, attributes[:, 1])

    del lookup
    return result


def materialize_sampled_subset(
    data,
    mask: torch.Tensor,
    sampler_seed: int,
    expected_count: int,
    shuffle: bool,
    fanout: int = 100,
    batch_size: int = 512,
    neighbor_sampler=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Materialize sampled two-hop UFE for target EOAs matching tabular notebooks."""
    import gc
    from torch_geometric.loader import NeighborLoader

    set_all_seeds(sampler_seed)
    fanout_by_relation = {et: [fanout, fanout] for et in data.edge_types}
    loader = NeighborLoader(
        data,
        input_nodes=("EOA", mask),
        num_neighbors=fanout_by_relation,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        neighbor_sampler=neighbor_sampler,
    )
    ids_parts, base_parts, ufe_parts, label_parts = [], [], [], []
    for batch in loader:
        n = int(batch["EOA"].batch_size)
        ids = batch["EOA"].n_id[:n].clone()
        base = batch["EOA"].x[:n].clone()
        labels = batch["EOA"].y[:n].clone()
        assert bool(torch.all((labels == 0) | (labels == 1)))
        # Ensure labels cannot be read during UFE construction.
        batch["EOA"].y[:] = -1
        if "CA" in batch.node_types and hasattr(batch["CA"], "y"):
            batch["CA"].y[:] = -1
        ufe = compute_ufe_by_node_type(batch)["EOA"][:n]
        assert ufe.shape == (n, EDGE_STATS_DIM) and bool(torch.isfinite(ufe).all())
        ids_parts.append(ids.cpu())
        base_parts.append(base.cpu())
        ufe_parts.append(ufe.cpu())
        label_parts.append(labels.cpu())
        del batch

    del loader
    gc.collect()
    ids_np = torch.cat(ids_parts).numpy().astype(np.int64, copy=False)
    base_np = torch.cat(base_parts).numpy().astype(np.float64, copy=True)
    ufe_np = torch.cat(ufe_parts).numpy().astype(np.float64, copy=True)
    labels_np = torch.cat(label_parts).numpy().astype(np.int64, copy=False)
    assert len(ids_np) == len(set(ids_np.tolist())) == expected_count
    assert set(ids_np.tolist()) == set(torch.where(mask)[0].tolist())
    assert np.isfinite(base_np).all() and np.isfinite(ufe_np).all()
    return ids_np, base_np, ufe_np, labels_np


def align_exact_to_ids(
    all_exact_ids: np.ndarray, all_exact_ufe12: np.ndarray, target_ids: np.ndarray
) -> np.ndarray:
    """Reorder exact UFE rows to match the exact row ordering of target_ids."""
    all_exact_ids = np.asarray(all_exact_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    positions = np.searchsorted(all_exact_ids, target_ids)
    assert np.all(positions < len(all_exact_ids))
    assert np.array_equal(all_exact_ids[positions], target_ids)
    return all_exact_ufe12[positions].astype(np.float64, copy=True)


def build_feature_matrix(
    base14: np.ndarray,
    ufe12: np.ndarray,
    mode: str,
    shuffle_seed: Optional[int] = None,
) -> np.ndarray:
    """Construct feature matrix for a given ablation mode (same row order as base14)."""
    assert base14.shape[1] == 14 and ufe12.shape[1] == EDGE_STATS_DIM
    assert base14.shape[0] == ufe12.shape[0]
    if mode == "base14":
        return base14.copy()
    if mode == "full_ufe":
        return np.concatenate([base14, ufe12], axis=1)
    if mode == "trans_in_sum":
        return np.concatenate([base14, ufe12[:, [TRANS_IN_SUM_UFE_INDEX]]], axis=1)
    if mode == "other11":
        return np.concatenate([base14, ufe12[:, OTHER11_UFE_INDICES]], axis=1)
    if mode == "shuffled":
        if shuffle_seed is None:
            raise ValueError("shuffle_seed is required when mode == 'shuffled'")
        rng = np.random.default_rng(shuffle_seed)
        perm = rng.permutation(len(ufe12))
        return np.concatenate([base14, ufe12[perm]], axis=1)
    raise ValueError(f"Unknown feature mode: {mode}")
