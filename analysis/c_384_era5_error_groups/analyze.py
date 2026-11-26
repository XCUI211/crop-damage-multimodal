from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path.cwd()
OUT = ROOT / 'analysis/c_384_era5_error_groups'
PRED = ROOT / 'results/image_resolution_ablation/C_full_image_384/validation_predictions_matched_image_only.csv'
ENV = ROOT / 'analysis/era5_integration_statistics/outputs/era5_enriched_samples.csv'
CLASSES = ['healthy', 'drought', 'weed']
FEATURES = ['era5_dewpoint_mean_10d_c', 'era5_dewpoint_mean_30d_c', 'era5_temperature_min_30d_c']
FEATURES += [f'era5_{band}_{stat}_{days}d_{unit}' for band, unit in [('mslp', 'hpa'), ('surface_pressure', 'hpa'), ('wind_u', 'm_s'), ('wind_v', 'm_s')] for days in [10, 30] for stat in ['mean', 'min', 'max']]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def describe(frame, keys):
    rows = []
    for labels, group in frame.groupby(keys, sort=False, dropna=False):
        if not isinstance(labels, tuple):
            labels = (labels,)
        for feature in FEATURES:
            values = group[feature].dropna()
            rows.append(dict(zip(keys, labels), feature=feature, group_samples=len(group), N=len(values), missing_count=int(group[feature].isna().sum()), median=values.median(), Q25=values.quantile(.25), Q75=values.quantile(.75), mean=values.mean(), standard_deviation=values.std(ddof=1), minimum=values.min(), maximum=values.max()))
    return pd.DataFrame(rows)

def main():
    if OUT.exists() and any(p.name != 'analyze.py' for p in OUT.iterdir()):
        raise RuntimeError('Output directory already contains results')
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in [PRED, ENV]}
    pred = pd.read_csv(PRED, dtype={'filename': str, 'farmer_unique_id': str})
    assert pred.filename.is_unique and pred['split'].eq('val').all()
    assert pred.true_label.isin([0, 1, 2]).all() and pred.predicted_label.isin([0, 1, 2]).all()
    probabilities = pred[[f'probability_{c}' for c in CLASSES]].to_numpy()
    assert np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    assert np.array_equal(probabilities.argmax(axis=1), pred.predicted_label.to_numpy())
    with ENV.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        assert set(FEATURES).issubset(reader.fieldnames)
        env = pd.DataFrame(row for row in reader if row['existing_split'] == 'val')
    assert env.filename.is_unique and set(env.filename) == set(pred.filename)
    columns = ['filename', 'farmer_unique_id', 'site_id', 'date', 'extent_raw', 'growth_stage', 'target_class', 'existing_split', 'era5_match_status'] + FEATURES
    joined = pred.merge(env[columns], on='filename', how='left', validate='one_to_one', suffixes=('', '_era5'))
    assert joined.farmer_unique_id.eq(joined.farmer_unique_id_era5).all()
    joined['true_class'] = joined.true_label.map(dict(enumerate(CLASSES)))
    joined['predicted_class'] = joined.predicted_label.map(dict(enumerate(CLASSES)))
    assert joined.true_class.eq(joined.target_class).all()
    assert joined.existing_split.eq('val').all()
    pd.to_datetime(joined['date'], errors='raise')
    assert joined[['site_id', 'date', 'farmer_unique_id']].ne('').all().all()
    for feature in FEATURES:
        joined[feature] = pd.to_numeric(joined[feature].replace('', np.nan), errors='raise')
        assert not np.isinf(joined[feature]).any()
    joined['confusion_type'] = joined.true_class + ' -> ' + joined.predicted_class
    joined['correct'] = joined.true_label.eq(joined.predicted_label)
    joined['true_order'] = joined.true_label
    joined['predicted_order'] = joined.predicted_label
    joined = joined.sort_values(['true_order', 'predicted_order', 'filename'])
    export = ['filename', 'true_class', 'predicted_class', 'confusion_type', 'probability_healthy', 'probability_drought', 'probability_weed', 'extent_raw', 'growth_stage', 'farmer_unique_id', 'site_id', 'date', 'split', 'era5_match_status'] + FEATURES
    errors = joined.loc[~joined.correct].copy()
    errors[export].rename(columns={'date': 'image_date', 'extent_raw': 'extent'}).to_csv(OUT / 'validation_384_error_samples_era5.csv', index=False)
    describe(errors, ['true_class', 'predicted_class', 'confusion_type']).to_csv(OUT / 'six_error_direction_statistics.csv', index=False)
    describe(joined, ['true_class', 'predicted_class', 'confusion_type']).to_csv(OUT / 'within_true_class_statistics.csv', index=False)
    joined[export].rename(columns={'date': 'image_date', 'extent_raw': 'extent'}).to_csv(OUT / 'aligned_validation_samples_era5.csv', index=False)
    counts = joined.groupby(['true_class', 'predicted_class', 'confusion_type'], sort=False).agg(samples=('filename', 'size'), farmers=('farmer_unique_id', 'nunique')).reset_index()
    counts.to_csv(OUT / 'group_counts.csv', index=False)
    comparisons = []
    for true in CLASSES:
        correct = joined.loc[(joined.true_class == true) & joined.correct]
        for predicted in CLASSES:
            if predicted == true:
                continue
            wrong = errors.loc[(errors.true_class == true) & (errors.predicted_class == predicted)]
            for feature in FEATURES:
                a, b = wrong[feature].dropna(), correct[feature].dropna()
                comparisons.append(dict(true_class=true, error_prediction=predicted, feature=feature, error_N=len(a), correct_N=len(b), error_median=a.median(), correct_median=b.median(), median_difference_error_minus_correct=a.median()-b.median(), error_mean=a.mean(), correct_mean=b.mean(), mean_difference_error_minus_correct=a.mean()-b.mean()))
    pd.DataFrame(comparisons).to_csv(OUT / 'error_vs_correct_descriptive_comparisons.csv', index=False)
    audit = []
    for field in ['extent_raw', 'growth_stage', 'farmer_unique_id', 'site_id', 'date'] + FEATURES:
        for scope, frame in [('all_validation', joined), ('validation_errors', errors)]:
            missing = frame[field].isna() | frame[field].eq('')
            audit.append(dict(scope=scope, field=field, samples=len(frame), available=int((~missing).sum()), missing=int(missing.sum())))
    pd.DataFrame(audit).to_csv(OUT / 'missingness_report.csv', index=False)
    assert all(digest(ROOT / path) == value for path, value in hashes.items())
    manifest = dict(sources_sha256=hashes, validation_samples=len(joined), correct_samples=int(joined.correct.sum()), error_samples=len(errors), selected_features=FEATURES, alignment='Exact validation filename sets and one to one joins with class farmer and split agreement', non_validation_handling='Only rows with existing_split val are retained from the mixed ERA5 CSV before feature conversion or analysis', statistics='Descriptive only with sample standard deviation ddof 1 and linear quartiles', pandas=pd.__version__, numpy=np.__version__)
    (OUT / 'source_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    lines = ['# Model C 384 validation errors and ERA5', '', f'Validation images: {len(joined)}. Correct: {int(joined.correct.sum())}. Errors: {len(errors)}. All errors are retained. Features: {len(FEATURES)}.', '', 'Model C uses full image 384 preprocessing and its saved validation predictions. No inference or training is performed. No test prediction file is opened. The mixed ERA5 source is streamed to retain validation rows only before numerical processing. Existing sources remain unchanged.', '', 'Filename sets match exactly. True classes, farmers and validation splits agree. Site, image date and extent are retained from the matched ERA5 table. The prediction source has no independent site or date fields, so these cannot be cross checked against predictions. Probabilities sum to one and their argmax agrees with the saved prediction.', '', '## Group counts', '', '| True class | Predicted class | Images | Farmers |', '|---|---|---:|---:|']
    for row in counts.itertuples():
        lines.append(f'| {row.true_class} | {row.predicted_class} | {row.samples} | {row.farmers} |')
    lines += ['', '## Reading the outputs', '', 'The error sample table includes every error sorted by true class then predicted class in healthy drought weed order. The within true class table includes all nine outcomes including correct predictions. The comparison table reports error minus correct mean and median differences within each true class. Missing values remain missing and available and missing counts are explicit. No sample is removed because a metadata field is missing.', '', 'All 27 features already exist in the ERA5 enriched table. Dewpoint and temperature are Celsius, pressures hPa and signed u and v components m/s. Window dates exclude image acquisition day. Wind component minima are signed component minima rather than minimum scalar wind speeds. No new environmental feature is invented.', '', 'Statistics use sample standard deviations and linear quartiles. This requested comparison is descriptive and no significance test or feature ranking is added. Repeated farmers and shared environmental observations limit independence. Differences in correctness within a true class do not establish separation from other true classes or demonstrate model improvement.', '', '## Outputs', '']
    lines += [f'- [{p.name}]({p.name})' for p in sorted(OUT.glob('*.csv'))]
    lines += ['', 'Reproduce from the project root with the project Python environment and analysis/c_384_era5_error_groups/analyze.py. Existing outputs are never overwritten.']
    (OUT / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    print(counts.to_string(index=False))
    print(json.dumps({'validation': len(joined), 'errors': len(errors), 'features': len(FEATURES), 'missing_feature_cells': int(joined[FEATURES].isna().sum().sum()), 'outputs': [str(p.relative_to(ROOT)) for p in sorted(OUT.iterdir())]}, indent=2))

if __name__ == '__main__':
    main()
