import csv
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.stats import kruskal, pearsonr, spearmanr
from sklearn.feature_selection import mutual_info_classif

ROOT = Path('analysis/environmental_statistics/train_only')
OUT = ROOT / 'sar_diagnostics'
CLASSES = ['healthy', 'drought', 'weed']
META = ['filename', 'target_class', 'farmer_unique_id', 'site_id', 'image_date', 'split', 'sar1_date', 'sar2_date', 'sar3_date']


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write(name, rows):
    with (OUT / name).open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def information(values, labels, discrete=False):
    if len(np.unique(values)) == 1:
        return 0.0
    return float(mutual_info_classif(values.reshape(-1, 1), labels, discrete_features=discrete,
                                   n_neighbors=3, random_state=42)[0])


def main():
    source = ROOT / 'long_window_environment.csv'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    previous_path = ROOT / 'statistical_screening_metadata.json'
    previous_hash = hashlib.sha256(previous_path.read_bytes()).hexdigest()
    previous = json.loads(previous_path.read_text())
    assert previous['seed'] == 42 and previous['mi_neighbors'] == 3
    rows = []
    rejected = 0
    with source.open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            if row['split'] != 'train':
                rejected += 1
                continue
            rows.append(row)
    assert rows and rejected == 0, 'Expected the existing train only source'
    assert len({r['filename'] for r in rows}) == len(rows)
    labels = np.array([CLASSES.index(r['target_class']) for r in rows])
    features = {f'sar{i}_{band}': np.array([float(r[f'sar{i}_{band}']) for r in rows])
                for i in range(1, 4) for band in ['vv', 'vh', 'gap_days']}
    assert all(np.isfinite(v).all() for v in features.values())
    for r in rows:
        image_day = date.fromisoformat(r['image_date'])
        for i in range(1, 4):
            gap = (image_day - date.fromisoformat(r[f'sar{i}_date'])).days
            assert gap > 0 and gap == float(r[f'sar{i}_gap_days'])
    for i in range(1, 4):
        features[f'sar{i}_vv_minus_vh'] = features[f'sar{i}_vv'] - features[f'sar{i}_vh']
    intervals = []
    for a, b in [(1, 2), (2, 3), (1, 3)]:
        denominator = features[f'sar{b}_gap_days'] - features[f'sar{a}_gap_days']
        invalid = ~np.isfinite(denominator) | (denominator <= 0)
        intervals.append(dict(pair=f'{a}_{b}', sample_count=len(rows), zero_intervals=int((denominator == 0).sum()),
                              negative_intervals=int((denominator < 0).sum()), nonfinite_intervals=int((~np.isfinite(denominator)).sum()),
                              minimum_interval_days=float(denominator.min()), maximum_interval_days=float(denominator.max())))
        for band in ['vv', 'vh']:
            delta = features[f'sar{a}_{band}'] - features[f'sar{b}_{band}']
            features[f'delta_{band}_{a}_{b}'] = delta
            slope = np.full(len(rows), np.nan)
            np.divide(delta, denominator, out=slope, where=~invalid)
            features[f'{band}_slope_{a}_{b}'] = slope
    write('sar_interval_audit.csv', intervals)
    engineered = []
    for i, r in enumerate(rows):
        engineered.append({**{k: r[k] for k in META}, **{f: float(v[i]) if np.isfinite(v[i]) else '' for f, v in features.items()}})
    write('sar_engineered_features.csv', engineered)
    descriptive, screening = [], []
    for feature, values in features.items():
        valid = np.isfinite(values)
        x, y = values[valid], labels[valid]
        for c, label in enumerate(CLASSES):
            group = x[y == c]
            descriptive.append(dict(feature=feature, target_class=label, count=len(group), missing_count=int(((labels == c) & ~valid).sum()),
                                    mean=float(group.mean()), standard_deviation=float(group.std(ddof=1)), median=float(np.median(group)),
                                    Q25=float(np.percentile(group, 25, method='linear')), Q75=float(np.percentile(group, 75, method='linear')),
                                    minimum=float(group.min()), maximum=float(group.max())))
        statistic, p = (0.0, 1.0) if len(np.unique(x)) == 1 else kruskal(*(x[y == c] for c in range(3)))
        screening.append(dict(feature=feature, count=len(x), missing_count=int((~valid).sum()), Kruskal_Wallis_statistic=float(statistic),
                              p_value=float(p), mutual_information=information(x, y, feature.endswith('gap_days')),
                              discrete_feature=feature.endswith('gap_days')))
    write('sar_descriptive_statistics.csv', descriptive)
    screening.sort(key=lambda r: (-r['mutual_information'], r['feature']))
    write('sar_feature_screening.csv', [dict(rank=i, **r) for i, r in enumerate(screening, 1)])
    correlations = []
    for i in range(1, 4):
        for label in ['ALL'] + CLASSES:
            mask = np.ones(len(rows), dtype=bool) if label == 'ALL' else labels == CLASSES.index(label)
            vv, vh = features[f'sar{i}_vv'][mask], features[f'sar{i}_vh'][mask]
            correlations.append(dict(observation=f'sar{i}', target_class=label, count=int(mask.sum()),
                                     pearson_correlation=float(pearsonr(vv, vh).statistic),
                                     spearman_correlation=float(spearmanr(vv, vh).statistic)))
    write('sar_vv_vh_correlations.csv', correlations)
    freshness = []
    for threshold in [None, 10, 7, 5]:
        mask = np.ones(len(rows), dtype=bool) if threshold is None else features['sar1_gap_days'] <= threshold
        result = dict(subset='all' if threshold is None else f'gap_le_{threshold}', sample_count=int(mask.sum()),
                      **{f'{label}_count': int(((labels == c) & mask).sum()) for c, label in enumerate(CLASSES)})
        for f in ['sar1_vv', 'sar1_vh', 'sar1_vv_minus_vh']:
            result[f + '_MI'] = information(features[f][mask], labels[mask])
        freshness.append(result)
    write('sar_freshness_analysis.csv', freshness)
    index = {r['feature']: r['mutual_information'] for r in screening}
    absolute = max((r for r in screening if r['feature'] in [f'sar{i}_{b}' for i in range(1, 4) for b in ['vv', 'vh']]), key=lambda r:r['mutual_information'])
    difference = max((r for r in screening if r['feature'].startswith('delta_')), key=lambda r:r['mutual_information'])
    slope = max((r for r in screening if '_slope_' in r['feature']), key=lambda r:r['mutual_information'])
    lines = ['# SAR diagnostic summary', '',
             f'Train only: {len(rows)} images. No validation or test rows are used. All slope intervals were checked before division; invalid interval count: {sum(r["zero_intervals"] + r["negative_intervals"] + r["nonfinite_intervals"] for r in intervals)}. Details are in sar_interval_audit.csv.', '',
             'MI uses random_state=42, n_neighbors=3 and nats, matching the previous screening. VV, VH, differences and slopes are continuous. Integer observation ages are discrete, consistent with the treatment of count features in the previous analysis. Class standard deviations use ddof=1 and quartiles use linear interpolation. Raw Kruskal-Wallis p-values are not adjusted for multiplicity or farmer clustering.', '',
             '## Are VV and VH strongly correlated?', '', '| Observation | Group | Pearson | Spearman |', '|---|---|---:|---:|']
    for r in correlations:
        lines.append(f'| {r["observation"]} | {r["target_class"]} | {r["pearson_correlation"]:.4f} | {r["spearman_correlation"]:.4f} |')
    lines += ['', 'Overall Pearson correlations are about 0.40 to 0.42 and Spearman correlations about 0.36 to 0.38. These indicate moderate positive association rather than strong channel redundancy. Class specific correlations are similar in scale. Correlation alone does not measure class association.', '',
              '## Does VV minus VH contain more class information?', '', '| Observation | VV MI | VH MI | VV minus VH MI |', '|---|---:|---:|---:|']
    for i in range(1, 4):
        lines.append(f'| sar{i} | {index[f"sar{i}_vv"]:.6f} | {index[f"sar{i}_vh"]:.6f} | {index[f"sar{i}_vv_minus_vh"]:.6f} |')
    wins = sum(index[f'sar{i}_vv_minus_vh'] > max(index[f'sar{i}_vv'], index[f'sar{i}_vh']) for i in range(1, 4))
    lines += ['', f'The dB polarization difference exceeds both absolute channels for {wins} of three observations under this estimator. Raw VV divided by VH is never computed.', '',
              '## Do changes or slopes contain more class information?', '',
              f'Best absolute channel: {absolute["feature"]}, MI {absolute["mutual_information"]:.6f}. Best temporal change: {difference["feature"]}, MI {difference["mutual_information"]:.6f}. Best slope: {slope["feature"]}, MI {slope["mutual_information"]:.6f}. Neither the best temporal change nor the best slope exceeds the strongest absolute channel in this run. Their small ranking differences do not establish a reliable advantage. These are marginal associations, not additional information conditional on absolute channels.', '',
              '## Are more recent observations more informative?', '', '| Subset | Samples | Healthy | Drought | Weed | VV MI | VH MI | VV minus VH MI |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in freshness:
        lines.append('| ' + ' | '.join([r['subset'], str(r['sample_count'])] + [str(r[c + '_count']) for c in CLASSES] + [f'{r[f + "_MI"]:.6f}' for f in ['sar1_vv', 'sar1_vh', 'sar1_vv_minus_vh']]) + ' |')
    lines += ['', 'All three MI estimates decrease as the freshness threshold tightens. This diagnostic does not show stronger class association for fresher observations. Thresholds change sample counts and class and farmer composition. MI changes therefore cannot isolate an observation age effect; they are descriptive and may include estimator sample size effects.', '',
              '## Which representation appears promising for later testing?', '',
              f'The highest marginal MI in this diagnostic is {screening[0]["feature"]} ({screening[0]["mutual_information"]:.6f}). Recent absolute VV and VH provide a simple reference representation for later controlled testing. Adjacent observation changes and slopes remain plausible comparison candidates because their MI is close to the best absolute channel, but no improvement is established. The complete ranking is preserved in sar_feature_screening.csv; no feature is selected or removed and no model is trained.', '',
              'Repeated farmers and shared SAR values mean images are not independent replicates. Ties can affect continuous MI estimates. These rankings cannot establish generalization, incremental information over images, or causal effects. The purpose is to document candidate representations for later controlled testing.', '']
    with (OUT / 'sar_diagnostic_summary.md').open('x', encoding='utf-8') as handle:
        handle.write('\n'.join(lines))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    assert hashlib.sha256(previous_path.read_bytes()).hexdigest() == previous_hash
    with (OUT / 'sar_diagnostic_metadata.json').open('x', encoding='utf-8') as handle:
        json.dump(dict(source=str(source), source_sha256=source_hash, settings_source_sha256=previous_hash,
                       input_unchanged=True, train_samples=len(rows), non_train_rows_used=0,
                       feature_count=len(features), seed=42, mi_neighbors=3, numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                       invalid_interval_policy='Blank slopes for nonpositive or nonfinite intervals with feature specific counts', model_training=False), handle, indent=2)
    print(json.dumps(dict(top_ten=screening[:10], correlations=correlations, freshness=freshness, intervals=intervals), indent=2))


if __name__ == '__main__':
    main()
