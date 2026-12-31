"""Nadeau-Bengio corrected resampled t-tests, Holm-Bonferroni, and TOST equivalence."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Union

import numpy as np
from scipy.stats import t as student_t


def _to_ratio_mean(test_train_ratios: Union[float, Sequence[float]]) -> float:
    arr = np.asarray(test_train_ratios, dtype=np.float64)
    return float(np.mean(arr))


def nadeau_bengio_paired(
    deltas_pp: Iterable[float],
    test_train_ratios: Union[float, Sequence[float]],
) -> Dict[str, float]:
    """Two-sided Nadeau-Bengio corrected t-test on split-level paired deltas (in pp)."""
    x = np.asarray(list(deltas_pp), dtype=np.float64)
    k = len(x)
    assert k >= 2, "Need at least 2 partitions"
    ratio_mean = _to_ratio_mean(test_train_ratios)
    mean_d = float(x.mean())
    var_d = float(np.var(x, ddof=1))
    se = float(np.sqrt((1.0 / k + ratio_mean) * var_d))
    df = k - 1
    if se == 0.0:
        t_stat = 0.0 if mean_d == 0.0 else float(np.sign(mean_d) * np.inf)
        p_raw = 1.0 if mean_d == 0.0 else 0.0
    else:
        t_stat = float(mean_d / se)
        p_raw = float(2.0 * student_t.sf(abs(t_stat), df))
    half95 = float(student_t.ppf(0.975, df) * se)
    half90 = float(student_t.ppf(0.95, df) * se)
    return {
        "k": k,
        "df": df,
        "ratio_mean": ratio_mean,
        "delta_pp": mean_d,
        "se_pp": se,
        "t_stat": t_stat,
        "p_two_sided_raw": p_raw,
        "ci95_low": mean_d - half95,
        "ci95_high": mean_d + half95,
        "ci90_low": mean_d - half90,
        "ci90_high": mean_d + half90,
        "wins": int(np.sum(x > 1e-12)),
    }


def tost_equivalence(
    deltas_pp: Iterable[float],
    test_train_ratios: Union[float, Sequence[float]],
    margin_pp: float = 0.5,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Two One-Sided Tests (TOST) with Nadeau-Bengio SE for [-margin_pp, +margin_pp]."""
    stats = nadeau_bengio_paired(deltas_pp, test_train_ratios)
    mean_d = stats["delta_pp"]
    se = stats["se_pp"]
    df = int(stats["df"])
    if se == 0.0:
        p_lower = 0.0 if mean_d > -margin_pp else 1.0
        p_upper = 0.0 if mean_d < margin_pp else 1.0
    else:
        t_lower = (mean_d - (-margin_pp)) / se
        t_upper = (margin_pp - mean_d) / se
        p_lower = float(student_t.sf(t_lower, df))
        p_upper = float(student_t.sf(t_upper, df))
    p_tost = max(p_lower, p_upper)
    return {
        **stats,
        "margin_pp": float(margin_pp),
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_tost": p_tost,
        "equivalent": bool(p_tost < alpha and stats["ci90_low"] > -margin_pp and stats["ci90_high"] < margin_pp),
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving input order."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adjusted_sorted = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(m, 0, -1)))
    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return [float(v) for v in adjusted]
