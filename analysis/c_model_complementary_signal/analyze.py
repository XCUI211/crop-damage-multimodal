import csv
import json
import hashlib
from pathlib import Path
from datetime import date, timedelta
from zipfile import ZipFile
from collections import defaultdict, Counter
import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.feature_selection import mutual_info_classif

OUT = Path('analysis/c_model_complementary_signal')
ROOT = Path('raw/EotG_data_final.tar/EotG_data_final_no_git/ancillary_data')
SOURCES = {
    'pred': Path('results/image_resolution_ablation/C_full_image_384/validation_predictions_matched_image_only.csv'),
    'meta': Path('analysis/m1_validation_metadata_errors/validation_error_metadata.csv'),
    'weather': Path('results/weather30_residual_ablation/aligned_weather_val.csv'),
    'sar': Path('results/mlp_multimodal_preliminary/sar_prepared_val.csv')}
WEATHER = [f'rain_sum_{n}d' for n in [10, 30, 60]] + ['rain_sum_days_31_60'] + [f'dry_days_{n}d' for n in [10, 30, 60]] + [f'longest_consecutive_dry_spell_{n}d' for n in [30, 60]] + [f'temp_{s}_{n}d' for s in ['mean', 'max', 'min'] for n in [10, 30, 60]]
SAR = ['sar1_vv', 'sar1_vh', 'sar1_vv_minus_vh', 'sar1_gap_days', 'sar2_vv', 'sar2_vh', 'sar3_vv', 'sar3_vh', 'delta_vv_1_2', 'delta_vh_1_2', 'delta_vv_1_3', 'delta_vh_1_3']
HASHES = {}
AUDIT = Counter()
CACHE = {}


def record(path):
    HASHES[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    record(path)
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def source(farmer, site, kind):
    key = farmer, site, kind
    if key in CACHE:
        return CACHE[key]
    suffix = {'era5': 'ERA5', 'tamsat': 'TAMSAT', 'sentinel': 'S2_R'}[kind]
    path = ROOT / kind / f'{farmer}_{site}_{suffix}.zip'
    if not path.exists():
        AUDIT[kind + '_missing_file'] += 1
        CACHE[key] = {}
        return {}
    record(path)
    with ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith('.json')]
        assert len(names) == 1
        data = json.loads(z.read(names[0]))
    buckets = defaultdict(set)
    for r in data:
        assert str(r['farmer_unique_id']) == farmer and str(r['site_id']) == site
        assert r['product'] == {'era5': 'ERA5', 'tamsat': 'TAMSAT', 'sentinel': 'COPERNICUS/S1_GRD'}[kind]
        band = r.get('band', 'rain')
        if band not in {'era5': ['mean_2m_air_temperature'], 'tamsat': ['rain'], 'sentinel': ['VV', 'VH']}[kind]:
            continue
        try:
            d, v = date.fromisoformat(r['date']), float(r.get('value'))
        except (ValueError, TypeError):
            AUDIT[kind + '_invalid_record'] += 1
            continue
        if not np.isfinite(v):
            AUDIT[kind + '_invalid_record'] += 1
            continue
        buckets[d, band].add(v)
    result = {}
    for (d, band), values in buckets.items():
        if len(values) != 1:
            AUDIT[kind + '_conflicting_day_band'] += 1
            continue
        result.setdefault(d, {})[band] = next(iter(values))
    CACHE[key] = result
    return result


def complete(values):
    return all(np.isfinite(v) for v in values)


def longest(values):
    best = run = 0
    for v in values:
        run = run + 1 if v <= 1 else 0
        best = max(best, run)
    return best


def save(name, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: '' if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v for k, v in r.items()})


def analyze(rows, features, cohort, weed=False):
    result = []
    for feature in features:
        valid = [r for r in rows if np.isfinite(r[feature])]
        x = np.array([r[feature] for r in valid if r['correct']])
        y = np.array([r[feature] for r in valid if not r['correct']])
        stat = pvalue = effect = mi = np.nan
        if len(x) and len(y):
            test = mannwhitneyu(y, x, alternative='two-sided', method='asymptotic')
            stat, pvalue = float(test.statistic), float(test.pvalue)
            effect = 2 * stat / (len(x) * len(y)) - 1
            values = np.array([r[feature] for r in valid])
            target = np.array([int(r['correct']) for r in valid])
            discrete = feature.startswith(('dry_days', 'longest_')) or feature.endswith('gap_days')
            if min(len(x), len(y)) >= 2:
                mi = 0.0 if len(set(values)) == 1 else float(mutual_info_classif(values.reshape(-1, 1), target, discrete_features=discrete, n_neighbors=3, random_state=42)[0])
        groups = [('C_correct', lambda r: r['correct']), ('C_wrong', lambda r: not r['correct'])]
        if weed:
            groups.append(('Weed_to_Healthy', lambda r: r['predicted_label'] == 0))
        for group, condition in groups:
            all_group = [r for r in rows if condition(r)]
            v = np.array([r[feature] for r in all_group if np.isfinite(r[feature])])
            n = len(v)
            result.append(dict(cohort=cohort, feature=feature, group=group, total_group_count=len(all_group), count=n, missing_count=len(all_group)-n,
                               mean=float(v.mean()) if n else np.nan, median=float(np.median(v)) if n else np.nan,
                               std=float(v.std(ddof=1)) if n > 1 else np.nan,
                               Q25=float(np.quantile(v, .25)) if n else np.nan, Q75=float(np.quantile(v, .75)) if n else np.nan,
                               correct_vs_wrong_U=stat, correct_vs_wrong_p_value=pvalue,
                               rank_biserial_wrong_minus_correct=effect, mutual_information_correctness=mi,
                               test_correct_count=len(x), test_wrong_count=len(y)))
    return result


def main():
    assert not (OUT / 'aligned_validation_features.csv').exists()
    tables = {k: read(p) for k, p in SOURCES.items()}
    indices = {}
    for k, records in tables.items():
        assert len(records) == 2020 and all(r['split'] == 'val' for r in records)
        indices[k] = {r['filename']: r for r in records}
        assert len(indices[k]) == len(records)
    assert all(set(x) == set(indices['pred']) for x in indices.values())
    rows, missing = [], []
    for p in tables['pred']:
        name = p['filename']
        m, w, s = [indices[k][name] for k in ['meta', 'weather', 'sar']]
        label = int(p['true_label'])
        assert label == int(m['true_label']) and ['healthy', 'drought', 'weed'][label] == w['target_class'] == s['target_class']
        assert p['farmer_unique_id'] == m['farmer_unique_id'] == w['farmer_unique_id'] == s['farmer_unique_id']
        assert m['site_id'] == w['site_id']
        if label == 0:
            continue
        row = dict(filename=name, split='val', true_label=label, predicted_label=int(p['predicted_label']), correct=int(p['predicted_label']) == label,
                   extent_raw=m['extent_raw'], farmer_unique_id=m['farmer_unique_id'], site_id=m['site_id'], image_date=w['image_date'])
        e = float(m['extent_raw']) if m['extent_raw'].strip() else np.nan
        row['extent_group'] = '10' if e == 10 else '20' if e == 20 else '>=30' if e >= 30 else 'MISSING' if not np.isfinite(e) else 'OTHER'
        d = date.fromisoformat(w['image_date'])
        farmer, site = m['farmer_unique_id'], m['site_id']
        if label == 1:
            rain, temp = source(farmer, site, 'tamsat'), source(farmer, site, 'era5')
            rv = [rain.get(d-timedelta(days=i), {}).get('rain', np.nan) for i in range(1, 61)]
            tv = [temp.get(d-timedelta(days=i), {}).get('mean_2m_air_temperature', np.nan) for i in range(1, 61)]
            for n in [10, 30, 60]:
                x, y = rv[:n], tv[:n]
                row[f'rain_sum_{n}d'] = float(np.sum(x)) if complete(x) else np.nan
                row[f'dry_days_{n}d'] = sum(v <= 1 for v in x) if complete(x) else np.nan
                if n != 10:
                    row[f'longest_consecutive_dry_spell_{n}d'] = longest(list(reversed(x))) if complete(x) else np.nan
                for stat, fn in [('mean', np.mean), ('max', np.max), ('min', np.min)]:
                    row[f'temp_{stat}_{n}d'] = float(fn(y)) if complete(y) else np.nan
            row['rain_sum_days_31_60'] = float(np.sum(rv[30:])) if complete(rv[30:]) else np.nan
            for f in ['rain_sum_30d', 'dry_days_30d', 'temp_mean_30d', 'temp_max_30d', 'temp_min_30d']:
                assert np.isclose(row[f], float(w[f]), rtol=1e-10, atol=1e-8)
            features = WEATHER
        else:
            sar = source(farmer, site, 'sentinel')
            days = sorted((x for x, bands in sar.items() if x < d and 'VV' in bands and 'VH' in bands), reverse=True)[:3]
            for i in range(1, 4):
                day = days[i-1] if len(days) >= i else None
                for band in ['vv', 'vh']:
                    row[f'sar{i}_{band}'] = sar[day][band.upper()] if day else np.nan
                row[f'sar{i}_gap_days'] = (d-day).days if day else np.nan
                row[f'sar{i}_date'] = day.isoformat() if day else ''
            row['sar1_vv_minus_vh'] = row['sar1_vv'] - row['sar1_vh']
            for j in [2, 3]:
                for band in ['vv', 'vh']:
                    row[f'delta_{band}_1_{j}'] = row[f'sar1_{band}'] - row[f'sar{j}_{band}']
            for f, old in [('sar1_vv', 'sentinel_vv'), ('sar1_vh', 'sentinel_vh'), ('sar1_gap_days', 'sentinel_age_days')]:
                assert np.isclose(row[f], float(s[old]))
            features = SAR
        for f in features:
            if not np.isfinite(row[f]):
                missing.append(dict(filename=name, true_label=label, feature=f, reason='Incomplete valid source coverage for required window or observation'))
        rows.append(row)
    drought = [r for r in rows if r['true_label'] == 1]
    weed = [r for r in rows if r['true_label'] == 2]
    outputs = {
        'drought_weather_correct_vs_wrong.csv': analyze(drought, WEATHER, 'all_drought'),
        'drought_low_extent_weather_correct_vs_wrong.csv': analyze([r for r in drought if r['extent_group'] in ['10', '20']], WEATHER, 'low_extent_drought'),
        'weed_sar_correct_vs_wrong.csv': analyze(weed, SAR, 'all_weed', True),
        'weed_sar_by_extent.csv': sum([analyze([r for r in weed if r['extent_group'] == e], SAR, 'weed_extent_'+e, True) for e in ['10', '20', '>=30', 'OTHER', 'MISSING'] if any(r['extent_group'] == e for r in weed)], [])}
    for name, records in outputs.items():
        save(name, records)
    save('aligned_validation_features.csv', rows)
    save('missing_feature_audit.csv', missing, ['filename', 'true_label', 'feature', 'reason'])
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in HASHES.items())
    manifest = dict(source_hashes=HASHES, raw_audit=dict(AUDIT), validation_count=2020, healthy_not_analyzed=869,
                    drought_count=len(drought), weed_count=len(weed), missing_feature_cells=len(missing),
                    MI_settings=dict(random_state=42, n_neighbors=3, units='nats'), test_accessed=False, model_training=False, all_sources_unchanged=True)
    with (OUT / 'source_manifest.json').open('x', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)
    print('COUNTS', len(drought), len(weed), 'missing cells', len(missing), 'raw audit', dict(AUDIT))
    for name, records in outputs.items():
        print(name)
        for r in records:
            if r['group'] == 'C_correct':
                print(r['cohort'], r['feature'], 'n', r['test_correct_count'], r['test_wrong_count'], 'MI', round(r['mutual_information_correctness'], 5), 'effect', round(r['rank_biserial_wrong_minus_correct'], 4), 'p', round(r['correct_vs_wrong_p_value'], 6))


if __name__ == '__main__':
    main()
