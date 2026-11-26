import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import kruskal
from sklearn.feature_selection import mutual_info_classif

OUT = Path('analysis/m1_hard_environment_diagnostic')
SOURCES = {
    'predictions': Path('results/mlp_multimodal_preliminary/validation_predictions_matched_image_only.csv'),
    'weather': Path('results/weather30_residual_ablation/aligned_weather_val.csv'),
    'sar': Path('results/mlp_multimodal_preliminary/sar_prepared_val.csv')}
CLASSES = ['healthy', 'drought', 'weed']
FEATURES = ['rain_sum_30d', 'dry_days_30d', 'temp_mean_30d', 'temp_min_30d', 'temp_max_30d', 'temp_std_30d', 'sar1_vv', 'sar1_vh']


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write(name, rows):
    with (OUT / name).open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mi(x, y, discrete):
    if np.unique(x).size == 1:
        return 0.0
    return float(mutual_info_classif(x.reshape(-1, 1), y, discrete_features=discrete, n_neighbors=3, random_state=42)[0])


def main():
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in SOURCES.values()}
    tables = {key: read(path) for key, path in SOURCES.items()}
    indices = {}
    for key, rows in tables.items():
        assert all(r['split'] == 'val' for r in rows)
        indices[key] = {r['filename']: r for r in rows}
        assert len(indices[key]) == len(rows)
    assert set(indices['predictions']) == set(indices['weather']) == set(indices['sar'])
    joined = []
    for p in tables['predictions']:
        w, s = indices['weather'][p['filename']], indices['sar'][p['filename']]
        assert p['farmer_unique_id'] == w['farmer_unique_id'] == s['farmer_unique_id']
        assert CLASSES[int(p['true_label'])] == w['target_class'] == s['target_class']
        row = dict(filename=p['filename'], farmer_unique_id=p['farmer_unique_id'], site_id=w['site_id'], split='val',
                   true_label=int(p['true_label']), predicted_label=int(p['predicted_label']), target_class=w['target_class'])
        row.update({f: float(w[f]) for f in FEATURES[:6]})
        row.update(sar1_vv=float(s['sentinel_vv']), sar1_vh=float(s['sentinel_vh']))
        joined.append(row)
    x = np.array([[r[f] for f in FEATURES] for r in joined])
    assert np.isfinite(x).all(), 'Missing environmental values require explicit handling'
    y = np.array([r['true_label'] for r in joined])
    hard = np.array([r['true_label'] != r['predicted_label'] for r in joined])
    assert hard.any()
    write('hard_subset_samples.csv', [r for r, keep in zip(joined, hard) if keep])
    descriptives, screening, comparisons = [], [], []
    for j, feature in enumerate(FEATURES):
        values, labels = x[hard, j], y[hard]
        for c, label in enumerate(CLASSES):
            group = values[labels == c]
            descriptives.append(dict(feature=feature, target_class=label, count=len(group), mean=float(group.mean()),
                                     median=float(np.median(group)), std=float(group.std(ddof=1)),
                                     Q25=float(np.percentile(group, 25, method='linear')), Q75=float(np.percentile(group, 75, method='linear'))))
        statistic, pvalue = (0.0, 1.0) if np.unique(values).size == 1 else kruskal(*(values[labels == c] for c in range(3)))
        full_mi, hard_mi = mi(x[:, j], y, feature == 'dry_days_30d'), mi(values, labels, feature == 'dry_days_30d')
        screening.append(dict(feature=feature, count=len(values), Kruskal_Wallis_statistic=float(statistic),
                              p_value=float(pvalue), mutual_information=hard_mi, discrete_feature=feature == 'dry_days_30d'))
        comparisons.append(dict(feature=feature, full_validation_count=len(y), hard_subset_count=len(labels),
                                full_validation_mi=full_mi, hard_subset_mi=hard_mi, hard_minus_full_mi=hard_mi - full_mi,
                                relative_mi_drop=(full_mi - hard_mi) / full_mi if full_mi > 0 else ''))
    screening.sort(key=lambda r: (-r['mutual_information'], r['feature']))
    comparisons.sort(key=lambda r: r['hard_minus_full_mi'])
    write('hard_subset_environment_statistics.csv', descriptives)
    write('hard_subset_feature_screening.csv', screening)
    write('full_vs_hard_mi_comparison.csv', comparisons)
    metadata = dict(m1='original first version matched_image_only', source_hashes=hashes,
                    sar_mapping={'sar1_vv': 'sentinel_vv', 'sar1_vh': 'sentinel_vh'},
                    sar_definition='Nearest valid earlier Sentinel observation from the existing validation SAR table',
                    full_count=len(joined), hard_count=int(hard.sum()), hard_class_counts={c: int(((y == i) & hard).sum()) for i, c in enumerate(CLASSES)},
                    hard_farmer_count=len({r['farmer_unique_id'] for r, keep in zip(joined, hard) if keep}),
                    missing_numeric_values=0, dropped_samples=0, seed=42, mi_neighbors=3, mi_units='nats',
                    discrete_features=['dry_days_30d'], class_std_ddof=1, quantile_method='linear',
                    test_data_used=False, model_training=False)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == sha for p, sha in hashes.items())
    with (OUT / 'diagnostic_metadata.json').open('x', encoding='utf-8') as handle:
        json.dump(metadata, handle, indent=2)
    print(json.dumps(dict(metadata=metadata, hard_screening=screening, mi_comparison=comparisons), indent=2))


if __name__ == '__main__':
    main()
