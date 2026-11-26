import csv
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

from analyze import FEATURES, bh_adjust, read_csv, summarize, svg_boxplot, write_csv


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "low_extent_reference_boxplots"


def run():
    OUT.mkdir(exist_ok=False)
    rows = read_csv(ROOT / "validation_predictions_era5.csv")
    subsets = [("extent_10", {"10"}), ("extent_20", {"20"}), ("extent_le_20", {"10", "20"})]
    comparisons = [
        ("drought_to_healthy_vs_healthy_to_healthy", ("drought", "healthy"), ("healthy", "healthy")),
        ("healthy_to_drought_vs_drought_to_drought", ("healthy", "drought"), ("drought", "drought")),
    ]
    output = []
    for subset, extents in subsets:
        for name, key_a, key_b in comparisons:
            # Extent only applies to the true drought member; healthy samples have no injury extent.
            group_a = [r for r in rows if (r["true_class"], r["predicted_class"]) == key_a and
                       (r["true_class"] != "drought" or r["extent_raw"] in extents)]
            group_b = [r for r in rows if (r["true_class"], r["predicted_class"]) == key_b and
                       (r["true_class"] != "drought" or r["extent_raw"] in extents)]
            for feature in FEATURES:
                a = np.asarray([float(r[feature]) for r in group_a], dtype=float)
                b = np.asarray([float(r[feature]) for r in group_b], dtype=float)
                if len(a) and len(b):
                    u, p = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
                    effect = 2 * u / (len(a) * len(b)) - 1
                else:
                    u = p = effect = ""
                sa, sb = summarize(a), summarize(b)
                output.append({"extent_subset": subset, "comparison": name, "feature": feature,
                               "group_a_n": sa["n"], "group_a_median": sa["median"], "group_a_q25": sa["q25"], "group_a_q75": sa["q75"],
                               "group_b_n": sb["n"], "group_b_median": sb["median"], "group_b_q25": sb["q25"], "group_b_q75": sb["q75"],
                               "mann_whitney_u": u, "p_value": p, "rank_biserial_a_minus_b": effect, "bh_q_value": ""})
                svg_boxplot(OUT / f"{subset}_{name}_{feature}.svg", name,
                            [("Group A", a), ("Group B", b)], feature)
    valid = [i for i, row in enumerate(output) if row["p_value"] != ""]
    q = bh_adjust([float(output[i]["p_value"]) for i in valid])
    for i, value in zip(valid, q):
        output[i]["bh_q_value"] = float(value)
    write_csv(ROOT / "low_extent_comparison_statistics.csv", output)
    print(f"Rebuilt {len(output)} low extent tests and {len(list(OUT.glob('*.svg')))} figures")


if __name__ == "__main__":
    run()
