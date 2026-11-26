import csv
from pathlib import Path

from analyze import FEATURES, read_csv, svg_boxplot


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures_all_comparisons"


def run():
    OUT.mkdir(exist_ok=False)
    rows = read_csv(ROOT / "validation_predictions_era5.csv")
    pair_specs = [
        ("drought_to_healthy_vs_healthy_to_healthy", ("drought", "healthy"), ("healthy", "healthy")),
        ("drought_to_weed_vs_weed_to_weed", ("drought", "weed"), ("weed", "weed")),
        ("healthy_to_drought_vs_drought_to_drought", ("healthy", "drought"), ("drought", "drought")),
        ("weed_to_drought_vs_drought_to_drought", ("weed", "drought"), ("drought", "drought")),
    ]
    for comparison, group_a, group_b in pair_specs:
        for feature in FEATURES:
            a = [float(r[feature]) for r in rows if (r["true_class"], r["predicted_class"]) == group_a]
            b = [float(r[feature]) for r in rows if (r["true_class"], r["predicted_class"]) == group_b]
            svg_boxplot(OUT / f"{comparison}_{feature}.svg", comparison, [("Group A", a), ("Group B", b)], feature)
    for extent_name, extent_fn in [("extent_10", lambda v: v == "10"), ("extent_20", lambda v: v == "20"), ("extent_le_20", lambda v: v in {"10", "20"})]:
        for comparison, group_a, group_b in [pair_specs[0], pair_specs[2]]:
            for feature in FEATURES:
                a = [float(r[feature]) for r in rows if extent_fn(r["extent_raw"]) and (r["true_class"], r["predicted_class"]) == group_a]
                b = [float(r[feature]) for r in rows if extent_fn(r["extent_raw"]) and (r["true_class"], r["predicted_class"]) == group_b]
                svg_boxplot(OUT / f"{extent_name}_{comparison}_{feature}.svg", f"{extent_name}: {comparison}", [("Group A", a), ("Group B", b)], feature)
    print(f"Created {len(list(OUT.glob('*.svg')))} comparison figures in {OUT}")


if __name__ == "__main__":
    run()
