import csv
import json
import hashlib
import importlib.util
from pathlib import Path
from datetime import date, timedelta
import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.feature_selection import mutual_info_classif

OUT = Path('analysis/c_model_confusion_pair_environment')
HELPER = Path('analysis/c_model_complementary_signal/analyze.py')
spec = importlib.util.spec_from_file_location('environment_helpers', HELPER)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
WEATHER = ['rain_sum_30d', 'rain_sum_60d', 'rain_sum_days_31_60', 'dry_days_30d', 'dry_days_60d', 'longest_consecutive_dry_spell_30d', 'longest_consecutive_dry_spell_60d', 'temp_mean_30d', 'temp_min_30d', 'temp_max_30d', 'temp_std_30d']
SAR = h.SAR


def save(name, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: '' if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v for k, v in r.items()})


def compare(first, second, features, pair, extent='ALL'):
    result = []
    for feature in features:
        x = np.array([r[feature] for r in first if np.isfinite(r[feature])])
        y = np.array([r[feature] for r in second if np.isfinite(r[feature])])
        u = p = effect = mi = np.nan
        if len(x) and len(y):
            test = mannwhitneyu(x, y, alternative='two-sided', method='asymptotic')
            u, p = float(test.statistic), float(test.pvalue)
            effect = 2 * u / (len(x) * len(y)) - 1
            v = np.concatenate([x, y])
            target = np.concatenate([np.ones(len(x), dtype=int), np.zeros(len(y), dtype=int)])
            discrete = feature.startswith(('dry_days', 'longest_')) or feature.endswith('gap_days')
            if min(len(x), len(y)) >= 2:
                mi = 0.0 if len(np.unique(v)) == 1 else float(mutual_info_classif(v.reshape(-1, 1), target, discrete_features=discrete, n_neighbors=3, random_state=42)[0])
        row = dict(pair=pair, error_extent=extent, feature=feature, reference_policy='All true reference class regardless of prediction or extent', mann_whitney_U=u, raw_p_value=p, rank_biserial_error_minus_reference=effect, mutual_information_group=mi)
        for prefix, values, rr in [('error', x, first), ('reference', y, second)]:
            n = len(values)
            row.update({prefix+'_total': len(rr), prefix+'_count': n, prefix+'_missing': len(rr)-n, prefix+'_farmers': len({r['farmer_unique_id'] for r in rr}),
                        prefix+'_mean': float(values.mean()) if n else np.nan, prefix+'_median': float(np.median(values)) if n else np.nan,
                        prefix+'_std': float(values.std(ddof=1)) if n > 1 else np.nan,
                        prefix+'_Q25': float(np.quantile(values, .25)) if n else np.nan, prefix+'_Q75': float(np.quantile(values, .75)) if n else np.nan})
        result.append(row)
    return result


def main():
    assert not (OUT / 'aligned_validation_features.csv').exists()
    h.record(HELPER)
    tables = {k: h.read(p) for k, p in h.SOURCES.items()}
    idx = {}
    for k, rr in tables.items():
        assert len(rr) == 2020 and all(r['split'] == 'val' for r in rr)
        idx[k] = {r['filename']: r for r in rr}
        assert len(idx[k]) == len(rr)
    assert all(set(v) == set(idx['pred']) for v in idx.values())
    rows, missing = [], []
    for p in tables['pred']:
        name = p['filename']
        m, w, s = [idx[k][name] for k in ['meta', 'weather', 'sar']]
        label = int(p['true_label'])
        assert int(m['true_label']) == label and ['healthy', 'drought', 'weed'][label] == w['target_class'] == s['target_class']
        assert p['farmer_unique_id'] == m['farmer_unique_id'] == w['farmer_unique_id'] == s['farmer_unique_id']
        assert m['site_id'] == w['site_id']
        r = dict(filename=name, split='val', true_label=label, predicted_label=int(p['predicted_label']), extent_raw=m['extent_raw'], growth_stage=m['growth_stage'], farmer_unique_id=m['farmer_unique_id'], site_id=m['site_id'], image_date=w['image_date'])
        farmer, site, d = r['farmer_unique_id'], r['site_id'], date.fromisoformat(r['image_date'])
        rain = h.source(farmer, site, 'tamsat')
        rv = [rain.get(d-timedelta(days=i), {}).get('rain', np.nan) for i in range(1, 61)]
        for n in [30, 60]:
            v = rv[:n]
            r[f'rain_sum_{n}d'] = float(np.sum(v)) if h.complete(v) else np.nan
            r[f'dry_days_{n}d'] = sum(x <= 1 for x in v) if h.complete(v) else np.nan
            r[f'longest_consecutive_dry_spell_{n}d'] = h.longest(list(reversed(v))) if h.complete(v) else np.nan
        r['rain_sum_days_31_60'] = float(np.sum(rv[30:])) if h.complete(rv[30:]) else np.nan
        for f in ['temp_mean_30d', 'temp_min_30d', 'temp_max_30d', 'temp_std_30d']:
            r[f] = float(w[f]) if w[f].strip() else np.nan
        for f in ['rain_sum_30d', 'dry_days_30d']:
            assert np.isclose(r[f], float(w[f]))
        sar = h.source(farmer, site, 'sentinel')
        days = sorted((day for day, b in sar.items() if day < d and 'VV' in b and 'VH' in b), reverse=True)[:3]
        for i in range(1, 4):
            day = days[i-1] if len(days) >= i else None
            for band in ['vv', 'vh']:
                r[f'sar{i}_{band}'] = sar[day][band.upper()] if day else np.nan
            r[f'sar{i}_gap_days'] = (d-day).days if day else np.nan
            r[f'sar{i}_date'] = day.isoformat() if day else ''
        r['sar1_vv_minus_vh'] = r['sar1_vv'] - r['sar1_vh']
        for j in [2, 3]:
            for band in ['vv', 'vh']:
                r[f'delta_{band}_1_{j}'] = r[f'sar1_{band}'] - r[f'sar{j}_{band}']
        for f, old in [('sar1_vv', 'sentinel_vv'), ('sar1_vh', 'sentinel_vh'), ('sar1_gap_days', 'sentinel_age_days')]:
            assert np.isclose(r[f], float(s[old]))
        for f in WEATHER + SAR:
            if not np.isfinite(r[f]):
                missing.append(dict(filename=name, feature=f, reason='Incomplete valid source coverage'))
        rows.append(r)
    healthy = [r for r in rows if r['true_label'] == 0]
    weed = [r for r in rows if r['true_label'] == 2]
    dh = [r for r in rows if r['true_label'] == 1 and r['predicted_label'] == 0]
    dw = [r for r in rows if r['true_label'] == 1 and r['predicted_label'] == 2]
    wh = [r for r in rows if r['true_label'] == 2 and r['predicted_label'] == 0]
    assert (len(healthy), len(weed), len(dh), len(dw), len(wh)) == (869, 764, 40, 55, 195)
    outputs = {
        'drought_to_healthy_vs_healthy_weather.csv': compare(dh, healthy, WEATHER, 'Drought_to_Healthy_vs_Healthy'),
        'drought_to_weed_vs_weed_weather.csv': compare(dw, weed, WEATHER, 'Drought_to_Weed_vs_Weed'),
        'weed_to_healthy_vs_healthy_sar.csv': compare(wh, healthy, SAR, 'Weed_to_Healthy_vs_Healthy')}
    low = []
    for first, features, pair in [(dh, WEATHER, 'Drought_to_Healthy_vs_Healthy'), (wh, SAR, 'Weed_to_Healthy_vs_Healthy')]:
        for extent in ['10', '20', '<=20']:
            rr = []
            for r in first:
                if not r['extent_raw'].strip():
                    continue
                e = float(r['extent_raw'])
                if (extent == '<=20' and e <= 20) or (extent != '<=20' and e == float(extent)):
                    rr.append(r)
            low.extend(compare(rr, healthy, features, pair, extent))
    outputs['low_extent_confusion_pair_analysis.csv'] = low
    for name, rr in outputs.items():
        save(name, rr)
    save('aligned_validation_features.csv', rows)
    save('missing_feature_audit.csv', missing, ['filename', 'feature', 'reason'])
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == v for p, v in h.HASHES.items())
    manifest = dict(source_hashes=h.HASHES, raw_audit=dict(h.AUDIT), validation_images=2020, missing_feature_cells=len(missing),
                    pair_counts={'pair1': [40, 869], 'pair2': [55, 764], 'pair3': [195, 869]}, extent_missing_in_errors=sum(not r['extent_raw'].strip() for r in dh+wh),
                    low_extent_reference='All true Healthy samples without extent filtering', source_files_unchanged=True, test_accessed=False, training=False)
    with (OUT / 'source_manifest.json').open('x', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)
    print('missing', len(missing), 'audit', dict(h.AUDIT))
    for name, rr in outputs.items():
        print(name)
        for r in rr:
            print(r['pair'], r['error_extent'], r['feature'], r['error_count'], r['reference_count'], 'means', round(r['error_mean'], 3), round(r['reference_mean'], 3), 'effect', round(r['rank_biserial_error_minus_reference'], 4), 'MI', round(r['mutual_information_group'], 5), 'p', round(r['raw_p_value'], 6))


if __name__ == '__main__':
    main()
