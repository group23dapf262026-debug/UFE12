"""Check Tables 4 and 5 from public partition aggregates. Requires NumPy and SciPy."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results/post_review"
sys.path.insert(0, str(HERE / "tabular/source"))
from ufe.statistics import holm_bonferroni, nadeau_bengio_paired, tost_equivalence

SEEDS = range(2001, 2021)
FILTERED = "exclude_conflicting_duplicate"
TABULAR = ("lr", "lightgbm", "rf")
GRAPH = ("metaifd", "graphsage", "gat")


def check(ok, context):
    if not ok:
        raise ValueError(f"Aggregate mismatch: {context}")


def equal(actual, expected, context):
    check(np.allclose(actual, expected, atol=1e-10, rtol=0), context)


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def vector(records, field):
    return np.array([float(r[field]) for r in records])


def check_tabular(folder, model, sensitivity, sizes):
    """Recompute both cohorts, including the two forms of the same bridge."""
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    split = rows(folder / "per_split_metrics.csv")
    variants = rows(folder / "variant_summary.csv")
    contrasts = rows(folder / "contrasts_summary.csv")
    check((len(split), len(variants), len(contrasts)) == (360, 18, 24), model)
    for cohort in ("original", FILTERED):
        summary = {r["variant"]: r for r in variants if r["cohort"] == cohort}
        check(len(summary) == 9 and set(summary) == set(protocol["variants"]), cohort)
        scores = {}
        pairs = sizes if cohort == FILTERED else [(1657, 553)] * 20
        ratios = [n_test / n_train for n_train, n_test in pairs]
        for name, avg in summary.items():
            subset = sorted((r for r in split if r["cohort"] == cohort and r["variant"] == name),
                            key=lambda x: int(x["split_seed"]))
            check([int(r["split_seed"]) for r in subset] == list(SEEDS), name)
            check(all(r["model"] == model for r in subset), name)
            equal([(int(r["n_train"]), int(r["n_test"])) for r in subset], pairs, name)
            equal(vector(subset, "test_train_ratio"), ratios, name)
            scores[name] = vector(subset, "macro_f1") * 100
            for metric in ("macro_f1", "fpr"):
                values = vector(subset, metric) * 100
                equal([values.mean(), values.std(ddof=1)],
                      [float(avg[metric + "_mean_pct"]), float(avg[metric + "_sd_pct"])], name)
            if cohort == FILTERED and name in ("base14", "sampled_full_ufe"):
                tag = "base" if name == "base14" else "plus"
                for metric in ("macro_f1", "fpr"):
                    equal(vector(subset, metric), vector(sensitivity[model, tag], metric), name)

        for mode in ("exact", "sampled"):
            scores[mode + "_gain"] = scores[mode + "_full_ufe"] - scores["base14"]
        tests = [r for r in contrasts if r["cohort"] == cohort]
        check(len({(r["lhs"], r["rhs"]) for r in tests}) == 12, cohort)
        families = {"exact_holm4": [], "sampled_holm4": []}
        for rec in tests:
            lhs, rhs = scores[rec["lhs"]], scores[rec["rhs"]]
            context = (model, cohort, rec["lhs"], rec["rhs"])
            tost = rec["test"] == "TOST"
            compute = tost_equivalence if tost else nadeau_bengio_paired
            result = compute(lhs - rhs, ratios)
            level = 90 if tost else 95
            p = result["p_tost" if tost else "p_two_sided_raw"]
            fields = ("mean_lhs_pct", "mean_rhs_pct", "delta_pp", "se_pp", "ci_level",
                      "ci_low", "ci_high", "p_raw", "wins", "ratio_mean")
            equal([float(rec[k]) for k in fields],
                  [lhs.mean(), rhs.mean(), result["delta_pp"], result["se_pp"], level,
                   result[f"ci{level}_low"], result[f"ci{level}_high"], p, result["wins"],
                   result["ratio_mean"]], context)
            if tost:
                check(float(rec["margin_pp"]) == 0.5 and rec["rule_met"] == str(result["equivalent"]), context)
            elif rec["test"] == "superiority":
                families[rec["family"]].append((p, rec))
        for family in families.values():
            check(len(family) == 4, cohort)
            adjusted = holm_bonferroni([item[0] for item in family])
            equal(adjusted, [float(r["p_holm"]) for _, r in family], (model, cohort, "Holm-4"))


def verify(folder):
    """Use a single difference per partition and the realized test/train ratio."""
    records = rows(folder / "sensitivity_per_split.csv")
    check(len(records) == 240, "pair count")
    sensitivity = {}
    for model in TABULAR + GRAPH:
        for tag in ("base", "plus"):
            subset = sorted((r for r in records if r["model"] == model and r["variant"] == tag),
                            key=lambda r: int(r["split_seed"]))
            check([int(r["split_seed"]) for r in subset] == list(SEEDS), (model, tag))
            sensitivity[model, tag] = subset

    sizes = []
    for model in GRAPH:
        saved = sorted(rows(folder / "gnn" / model / "v2_20split_per_split.csv"),
                       key=lambda r: r["split_key"])
        check([r["split_key"] for r in saved] == [f"V2_split_{i}" for i in SEEDS], model)
        check(all(sum(int(r[k]) for k in ("n_train", "n_val", "n_test")) == 2761 for r in saved), model)
        counts = [(int(r["n_train"]), int(r["n_test"])) for r in saved]
        check(not sizes or sizes == counts, model)
        sizes = counts
        for tag in ("base", "plus"):
            equal(vector(saved, tag), vector(sensitivity[model, tag], "macro_f1"), (model, tag))

    for model in TABULAR:
        check_tabular(folder / "tabular" / model, model, sensitivity, sizes)
    print("Table 4 and supplement: 54 variant means and 72 contrast rows verified.")

    names = {"logistic_regression": "lr", "random_forest": "rf"}
    primary = {names.get(r["model_key"], r["model_key"]): 100 * float(r["mean_delta"])
               for r in rows(RESULTS.parent / "matched/paired_comparisons.csv")}
    ratios = [n_test / n_train for n_train, n_test in sizes]
    reported = rows(folder / "holm6_sensitivity.csv")
    check(len(reported) == 6 and {r["model"] for r in reported} == set(TABULAR + GRAPH), "models")
    raw = []
    for rec in reported:
        model = rec["model"]
        base, plus = (sensitivity[model, key] for key in ("base", "plus"))
        x, y = vector(base, "macro_f1") * 100, vector(plus, "macro_f1") * 100
        nb = nadeau_bengio_paired(y - x, ratios)
        raw.append(nb["p_two_sided_raw"])
        fields = ("paper_delta_pp", "base_pct", "plus_pct", "delta_pp", "ci95_low_pp", "ci95_high_pp",
                  "p_raw", "wins", "base_fpr_pct", "plus_fpr_pct", "se_pp", "mean_test_train_ratio")
        equal([float(rec[k]) for k in fields],
              [primary[model], x.mean(), y.mean(), nb["delta_pp"], nb["ci95_low"], nb["ci95_high"],
               raw[-1], nb["wins"], vector(base, "fpr").mean() * 100, vector(plus, "fpr").mean() * 100,
               nb["se_pp"], nb["ratio_mean"]], model)
    adjusted = holm_bonferroni(raw)
    equal(adjusted, vector(reported, "p_holm6"), "Holm-6")
    for rec, p in zip(reported, adjusted):
        passed = float(rec["delta_pp"]) >= 0.5 and float(rec["ci95_low_pp"]) > 0 and p < 0.05
        check(str(passed) == rec["rule_met"], rec["model"])
        print(f"{rec['name']:12} {float(rec['delta_pp']):+.2f} pp, {rec['wins']}/20, Holm p={p:.5g}")
    print("Table 5 verified from 120 paired partition results.")


if __name__ == "__main__":
    verify(RESULTS)
