import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.stats import kruskal
from sklearn.feature_selection import mutual_info_classif

CLASSES = ['healthy', 'drought', 'weed']
META = ['filename', 'target_class', 'farmer_unique_id', 'site_id', 'image_date', 'split']
BASES = ['temp_mean', 'temp_max', 'temp_min', 'temp_std', 'rain_sum', 'rain_mean', 'rain_max', 'dry_days']


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    with path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    return dict(count=len(values), mean=float(np.mean(values)), standard_deviation=float(np.std(values, ddof=1)),
                median=float(np.median(values)), percentile_25=float(np.percentile(values, 25, method='linear')),
                percentile_75=float(np.percentile(values, 75, method='linear')), minimum=float(np.min(values)), maximum=float(np.max(values)))


def mi(values, labels, discrete=False):
    if len(np.unique(values)) == 1:
        return 0.0
    return float(mutual_info_classif(values.reshape(-1, 1), labels, discrete_features=discrete,
                                   n_neighbors=3, random_state=42)[0])


def engineer(matrix, days):
    temp, rain = matrix[:, :days], matrix[:, days:2 * days]
    values = [temp.mean(1), temp.max(1), temp.min(1), temp.std(1, ddof=0),
              rain.sum(1), rain.mean(1), rain.max(1), (rain <= 1).sum(1)]
    result = dict(zip([f'{name}_{days}d' for name in BASES], values))
    if days == 30:
        for n in [10, 20]:
            result[f'rain_sum_{n}d'] = rain[:, -n:].sum(1)
            result[f'temp_mean_{n}d'] = temp[:, -n:].mean(1)
    return result


def main(root):
    input_paths = [root / f'{w}_window_environment.csv' for w in ['short', 'long']]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in input_paths}
    names = [f'{w}_window_{kind}.csv' for w in ['short', 'long'] for kind in ['descriptive_statistics', 'engineered_for_statistics']]
    names += ['class_summary_statistics.csv', 'environmental_feature_screening.csv', 'matched_short_long_samples.csv',
              'matched_window_comparison.csv', 'statistical_screening_summary.md', 'statistical_screening_metadata.json']
    if any((root / name).exists() for name in names):
        raise FileExistsError('Existing statistical outputs will not be overwritten')
    datasets, descriptive, screening, class_summary = {}, {}, [], []
    for window, days, sar_count in [('short', 10, 1), ('long', 30, 3)]:
        rows = read(root / f'{window}_window_environment.csv')
        assert len(rows) == len({r['filename'] for r in rows})
        assert set(r['target_class'] for r in rows) == set(CLASSES)
        features = [f'{k}_d{d}' for k in ['temp', 'rain'] for d in range(days, 0, -1)]
        features += [f'sar{i}_{v}' for i in range(1, sar_count + 1) for v in ['vv', 'vh', 'gap_days']]
        matrix = np.array([[float(r[f]) for f in features] for r in rows], dtype=float)
        assert np.isfinite(matrix).all(), 'Missing or nonfinite input values require explicit handling'
        labels = np.array([CLASSES.index(r['target_class']) for r in rows])
        desc = []
        for j, feature in enumerate(features):
            for c, label in enumerate(CLASSES):
                desc.append(dict(target_class=label, feature=feature, **stats(matrix[labels == c, j])))
        write(root / f'{window}_window_descriptive_statistics.csv', desc)
        descriptive[window] = desc
        engineered = engineer(matrix, days)
        output_rows = [{**{k: r[k] for k in META}, **{f: float(v[i]) for f, v in engineered.items()}} for i, r in enumerate(rows)]
        write(root / f'{window}_window_engineered_for_statistics.csv', output_rows)
        for feature, values in engineered.items():
            groups = [values[labels == c] for c in range(3)]
            if len(np.unique(values)) == 1:
                statistic, p = 0.0, 1.0
            else:
                statistic, p = kruskal(*groups, nan_policy='raise')
            screening.append(dict(feature=feature, window=window, Kruskal_Wallis_statistic=float(statistic),
                                  p_value=float(p), mutual_information=mi(values, labels, feature.startswith('dry_days')),
                                  sample_count=len(values), discrete_feature=feature.startswith('dry_days')))
            for c, label in enumerate(CLASSES):
                s = stats(groups[c])
                class_summary.append(dict(feature=feature, window=window, target_class=label,
                                          mean=s['mean'], standard_deviation=s['standard_deviation'], median=s['median'], sample_count=s['count']))
        datasets[window] = dict(rows=rows, labels=labels, engineered=engineered, features=features, matrix=matrix)
    write(root / 'class_summary_statistics.csv', class_summary)
    screening.sort(key=lambda r: (-r['mutual_information'], r['window'], r['feature']))
    write(root / 'environmental_feature_screening.csv', screening)
    short, long = datasets['short'], datasets['long']
    long_index = {r['filename']: i for i, r in enumerate(long['rows'])}
    short_indices = [i for i, r in enumerate(short['rows']) if r['filename'] in long_index]
    long_indices = [long_index[short['rows'][i]['filename']] for i in short_indices]
    assert short_indices, 'No matched samples'
    matched = []
    for i, j in zip(short_indices, long_indices):
        a, b = short['rows'][i], long['rows'][j]
        assert all(a[k] == b[k] for k in META), 'Matched metadata mismatch'
        matched.append({k: a[k] for k in META})
    write(root / 'matched_short_long_samples.csv', matched)
    comparisons = []
    labels = short['labels'][short_indices]
    for base in BASES:
        a = short['engineered'][base + '_10d'][short_indices]
        b = long['engineered'][base + '_30d'][long_indices]
        for label in ['ALL'] + CLASSES:
            mask = np.ones(len(labels), dtype=bool) if label == 'ALL' else labels == CLASSES.index(label)
            sa, sb, sd = stats(a[mask]), stats(b[mask]), stats((b - a)[mask])
            comparisons.append(dict(summary_variable=base, target_class=label, matched_count=int(mask.sum()),
                                    short_feature=base + '_10d', long_feature=base + '_30d',
                                    short_mean=sa['mean'], short_standard_deviation=sa['standard_deviation'], short_median=sa['median'],
                                    long_mean=sb['mean'], long_standard_deviation=sb['standard_deviation'], long_median=sb['median'],
                                    paired_long_minus_short_mean=sd['mean'], paired_long_minus_short_standard_deviation=sd['standard_deviation'],
                                    paired_long_minus_short_median=sd['median'],
                                    short_mutual_information=mi(a, labels, base == 'dry_days') if label == 'ALL' else '',
                                    long_mutual_information=mi(b, labels, base == 'dry_days') if label == 'ALL' else ''))
    write(root / 'matched_window_comparison.csv', comparisons)
    for f in ['rain_sum_10d', 'temp_mean_10d']:
        np.testing.assert_allclose(short['engineered'][f][short_indices], long['engineered'][f][long_indices], rtol=0, atol=1e-10)
    overall = [r for r in comparisons if r['target_class'] == 'ALL']
    wins = sum(r['long_mutual_information'] > r['short_mutual_information'] for r in overall)
    lines = ['# Environmental statistical screening', '', '## Scope and completeness', '',
             'This is descriptive analysis of all existing splits. No classifiers, plots, feature selection or changes to original tables were made. Test rows are included only in these descriptive and association summaries. These rankings must not be used to tune or select models while treating the same test split as untouched.', '',
             '| Window | Healthy | Drought | Weed | Total | Missing numerical cells |', '|---|---:|---:|---:|---:|---:|']
    for w, data in datasets.items():
        counts = Counter(r['target_class'] for r in data['rows'])
        lines.append('| ' + ' | '.join([w] + [str(counts[c]) for c in CLASSES] + [str(len(data['rows'])), '0']) + ' |')
    lines += ['', f'Matched images: {len(matched)}. Short only: {len(short["rows"]) - len(matched)}. Long only: {len(long["rows"]) - len(matched)}. No rows were omitted from the input tables. There is no numerical completeness difference between the two tables.', '',
              '## Methods', '',
              'Class descriptive standard deviations use ddof=1. Within image temperature standard deviations use ddof=0 because they describe the complete specified daily window. Quantiles use linear interpolation. Dry days count rainfall <= 1 mm/day. Ten and twenty day summaries in the long table use the most recent ten and twenty days, respectively. No standardization, imputation or temperature unit conversion is performed.', '',
              'Kruskal-Wallis uses tie correction and raw unadjusted p-values. Mutual information is in nats, estimated separately for each feature with random_state=42 and n_neighbors=3. Dry day counts are discrete; other engineered features are continuous. Constant features receive H=0, p=1 and MI=0. No feature is removed. Duplicate ten day feature definitions in the two windows are retained and identified by window.', '',
              'Observations are images rather than independent farmers. Repeated farmers, sites and shared daily measurements can inflate apparent evidence, and ties can affect continuous MI estimates. The requested tests do not adjust for clustering, site, season or multiple comparisons. Small p-values are not evidence of practical importance or causation. MI rankings are descriptive estimates, not model performance or independent incremental information.', '',
              'Methods: [SciPy Kruskal-Wallis](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kruskal.html) and [scikit-learn mutual information](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_classif.html).', '',
              '## Strongest weather associations', '', '| Rank | Window | Feature | MI in nats |', '|---:|---|---|---:|']
    for i, r in enumerate(screening[:10], 1):
        lines.append(f'| {i} | {r["window"]} | {r["feature"]} | {r["mutual_information"]:.6f} |')
    lines += ['', '## Matched ten versus thirty day summaries', '',
              f'Thirty day MI is larger for {wins} of the eight corresponding summaries on identical images. This is a feature specific descriptive comparison, not a blanket conclusion about window usefulness. Total rainfall and dry day counts have different exposure lengths, so their raw magnitudes are not directly comparable.', '',
              '| Summary | Ten day MI | Thirty day MI |', '|---|---:|---:|']
    for r in overall:
        lines.append(f'| {r["summary_variable"]} | {r["short_mutual_information"]:.6f} | {r["long_mutual_information"]:.6f} |')
    lines += ['', '## SAR by class', '', 'The nearest SAR observation is the same for matched short and long samples. Values retain source units. The table below reports the three observations from the long window table.', '',
              '| Feature | Class | Mean | Median | Q25 | Q75 | Min | Max |', '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in descriptive['long']:
        if r['feature'].startswith('sar'):
            lines.append('| ' + ' | '.join([r['feature'], r['target_class']] + [f'{r[k]:.3f}' for k in ['mean', 'median', 'percentile_25', 'percentile_75', 'minimum', 'maximum']]) + ' |')
    lines += ['', 'SAR gap distributions are included above. Larger gaps identify older observations; there is no maximum SAR age restriction. Differences between classes can reflect observation timing and sample composition as well as environmental variation. No causal or model performance conclusion is drawn.', '',
              '## Reproduction and outputs', '',
              'Run `.\\.venv\\Scripts\\python.exe -B -u analysis/environmental_statistics/statistical_screening.py` from the project root. The script refuses to overwrite existing statistical outputs. Source hashes and package versions are recorded in statistical_screening_metadata.json.', '']
    for name in names:
        lines.append(f'- [{name}]({name})')
    with (root / 'statistical_screening_summary.md').open('x', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == hashes[p.name] for p in input_paths)
    metadata = dict(input_sha256=hashes, input_tables_unchanged=True, numpy_version=np.__version__, scipy_version=scipy.__version__,
                    sklearn_version=sklearn.__version__, seed=42, mi_neighbors=3, mi_units='nats', class_std_ddof=1,
                    temporal_std_ddof=0, quantile_method='linear', dry_day_threshold_mm=1, tests_cluster_adjusted=False,
                    p_values_adjusted=False, scope='All splits for descriptive analysis only', model_training=False,
                    test_model_evaluation=False, matched_samples=len(matched), output_files=[str(root / name) for name in names])
    with (root / 'statistical_screening_metadata.json').open('x', encoding='utf-8') as handle:
        json.dump(metadata, handle, indent=2)
    print(json.dumps(dict(outputs=metadata['output_files'], top_ten=screening[:10], matched_samples=len(matched), thirty_day_mi_larger_count=wins), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Descriptive environmental statistics only')
    parser.add_argument('--directory', type=Path, default=Path('analysis/environmental_statistics'))
    main(parser.parse_args().directory)
