from typing import Dict,List
import pandas as pd
import numpy as np
from .features import FEATURE_VARIANTS
from .splits import RESPLIT_SEEDS,COHORTS
from .statistics import holm_bonferroni,nadeau_bengio_paired,tost_equivalence

VARIANT_SPECS = {
    "base14": (None, "base14"),
    "sampled_full_ufe": ("sampled", "full_ufe"),
    "sampled_trans_in_sum": ("sampled", "trans_in_sum"),
    "sampled_other11": ("sampled", "other11"),
    "sampled_shuffled": ("sampled", "shuffled"),
    "exact_full_ufe": ("exact", "full_ufe"),
    "exact_trans_in_sum": ("exact", "trans_in_sum"),
    "exact_other11": ("exact", "other11"),
    "exact_shuffled": ("exact", "shuffled"),
}

# Post-review contrast definitions per cohort.
# Family 1 ("bridge_descriptive"): 2 equivalent representations of one comparison linking sampled & exact full UFE.
# Family 2 ("sampled_holm4"): 4 superiority contrasts under sampled UFE (Holm-4).
# Family 3 ("exact_holm4"): 4 superiority contrasts under exact UFE (Holm-4).
# Family 4 ("tost_control"): 2 TOST equivalence controls (±0.5 pp margin, 90% CI).
CONTRAST_SPECS = [
    ("sampled_full_ufe", "base14", "superiority", "sampled_holm4"),
    ("sampled_trans_in_sum", "base14", "superiority", "sampled_holm4"),
    ("sampled_full_ufe", "sampled_trans_in_sum", "superiority", "sampled_holm4"),
    ("sampled_other11", "base14", "superiority", "sampled_holm4"),
    ("sampled_shuffled", "base14", "TOST", "tost_control"),
    ("exact_full_ufe", "base14", "superiority", "exact_holm4"),
    ("exact_trans_in_sum", "base14", "superiority", "exact_holm4"),
    ("exact_full_ufe", "exact_trans_in_sum", "superiority", "exact_holm4"),
    ("exact_other11", "base14", "superiority", "exact_holm4"),
    ("exact_shuffled", "base14", "TOST", "tost_control"),
    ("exact_full_ufe", "sampled_full_ufe", "descriptive_bridge", "bridge_descriptive"),
]


def _gain_difference_row(per_split_df: pd.DataFrame, cohort: str, ratios: List[float]) -> Dict:
    sub = per_split_df[per_split_df["cohort"] == cohort]
    piv = sub.pivot(index="split_seed", columns="variant", values="macro_f1").loc[RESPLIT_SEEDS] * 100.0
    sampled_gain = piv["sampled_full_ufe"] - piv["base14"]
    exact_gain = piv["exact_full_ufe"] - piv["base14"]
    diff = exact_gain - sampled_gain
    st = nadeau_bengio_paired(diff.to_numpy(), ratios)
    return {
        "cohort": cohort,
        "family": "bridge_descriptive",
        "test": "descriptive_bridge",
        "lhs": "exact_gain",
        "rhs": "sampled_gain",
        "mean_lhs_pct": float(exact_gain.mean()),
        "mean_rhs_pct": float(sampled_gain.mean()),
        "delta_pp": st["delta_pp"],
        "se_pp": st["se_pp"],
        "ci_level": 95,
        "ci_low": st["ci95_low"],
        "ci_high": st["ci95_high"],
        "p_raw": st["p_two_sided_raw"],
        "p_holm": np.nan,
        "wins": st["wins"],
        "ratio_mean": st["ratio_mean"],
        "margin_pp": np.nan,
        "rule_met": np.nan,
    }


def summarize(model_key,model_dir,per_split_df):
    # Variant summary table
    var_rows = []
    for cohort in COHORTS:
        sub_c = per_split_df[per_split_df["cohort"] == cohort]
        for variant in FEATURE_VARIANTS:
            sub = sub_c[sub_c["variant"] == variant]
            f1_pct = sub["macro_f1"] * 100.0
            fpr_pct = sub["fpr"] * 100.0
            var_rows.append(
                {
                    "model": model_key,
                    "cohort": cohort,
                    "variant": variant,
                    "n_splits": int(len(sub)),
                    "macro_f1_mean_pct": float(f1_pct.mean()),
                    "macro_f1_sd_pct": float(f1_pct.std(ddof=1)),
                    "fpr_mean_pct": float(fpr_pct.mean()),
                    "fpr_sd_pct": float(fpr_pct.std(ddof=1)),
                    "pr_auc_mean_pct": float((sub["pr_auc"] * 100.0).mean()),
                    "roc_auc_mean_pct": float((sub["roc_auc"] * 100.0).mean()),
                    "mcc_mean": float(sub["mcc"].mean()),
                    "avg_unique_score_vectors": float(sub["unique_score_vectors"].mean()),
                }
            )
    var_df = pd.DataFrame(var_rows)
    var_df.to_csv(model_dir / "variant_summary.csv", index=False)

    # Contrast summary table
    contrast_rows = []
    for cohort in COHORTS:
        sub_c = per_split_df[per_split_df["cohort"] == cohort]
        ratios_df = sub_c[sub_c["variant"] == "base14"].set_index("split_seed").loc[RESPLIT_SEEDS]
        ratios = ratios_df["test_train_ratio"].tolist()
        piv = sub_c.pivot(index="split_seed", columns="variant", values="macro_f1").loc[RESPLIT_SEEDS] * 100.0

        fam_rows: Dict[str, List[Dict]] = {}
        for lhs, rhs, test_kind, family in CONTRAST_SPECS:
            diffs = (piv[lhs] - piv[rhs]).to_numpy()
            if test_kind == "TOST":
                st = tost_equivalence(diffs, ratios, margin_pp=0.5, alpha=0.05)
                row = {
                    "model": model_key,
                    "cohort": cohort,
                    "family": family,
                    "test": test_kind,
                    "lhs": lhs,
                    "rhs": rhs,
                    "mean_lhs_pct": float(piv[lhs].mean()),
                    "mean_rhs_pct": float(piv[rhs].mean()),
                    "delta_pp": st["delta_pp"],
                    "se_pp": st["se_pp"],
                    "ci_level": 90,
                    "ci_low": st["ci90_low"],
                    "ci_high": st["ci90_high"],
                    "p_raw": st["p_tost"],
                    "p_holm": np.nan,
                    "wins": st["wins"],
                    "ratio_mean": st["ratio_mean"],
                    "margin_pp": 0.5,
                    "rule_met": bool(st["equivalent"]),
                }
            else:
                st = nadeau_bengio_paired(diffs, ratios)
                row = {
                    "model": model_key,
                    "cohort": cohort,
                    "family": family,
                    "test": test_kind,
                    "lhs": lhs,
                    "rhs": rhs,
                    "mean_lhs_pct": float(piv[lhs].mean()),
                    "mean_rhs_pct": float(piv[rhs].mean()),
                    "delta_pp": st["delta_pp"],
                    "se_pp": st["se_pp"],
                    "ci_level": 95,
                    "ci_low": st["ci95_low"],
                    "ci_high": st["ci95_high"],
                    "p_raw": st["p_two_sided_raw"],
                    "p_holm": np.nan,
                    "wins": st["wins"],
                    "ratio_mean": st["ratio_mean"],
                    "margin_pp": np.nan,
                    "rule_met": np.nan,
                }
            fam_rows.setdefault(family, []).append(row)

        for family in ("sampled_holm4", "exact_holm4"):
            rows = fam_rows[family]
            adj = holm_bonferroni([r["p_raw"] for r in rows])
            for r, p_h in zip(rows, adj):
                r["p_holm"] = p_h
                r["rule_met"] = bool(r["delta_pp"] >= 0.5 and r["ci_low"] > 0.0 and p_h < 0.05)

        for rows in fam_rows.values():
            contrast_rows.extend(rows)

        gd = _gain_difference_row(per_split_df, cohort, ratios)
        gd["model"] = model_key
        contrast_rows.append(gd)

    contrast_df = pd.DataFrame(contrast_rows)
    contrast_df.to_csv(model_dir / "contrasts_summary.csv", index=False)
