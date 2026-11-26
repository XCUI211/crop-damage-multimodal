import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict, OrderedDict
from datetime import date, timedelta
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import kruskal, mannwhitneyu, norm, rankdata, spearmanr

CLASSES = ['healthy', 'drought', 'weed']
RAW_BANDS = {
    'mean_2m_air_temperature': ('temperature', 'K to C', 'Daily mean air temperature minus 273.15'),
    'minimum_2m_air_temperature': ('temperature', 'K to C', 'Daily minimum air temperature minus 273.15'),
    'maximum_2m_air_temperature': ('temperature', 'K to C', 'Daily maximum air temperature minus 273.15'),
    'dewpoint_2m_temperature': ('temperature', 'K to C', 'Daily dewpoint temperature minus 273.15'),
    'total_precipitation': ('precipitation', 'm to mm', 'Daily precipitation multiplied by 1000'),
    'mean_sea_level_pressure': ('pressure', 'Pa to hPa', 'Daily pressure divided by 100'),
    'surface_pressure': ('pressure', 'Pa to hPa', 'Daily pressure divided by 100'),
    'u_component_of_wind_10m': ('wind', 'm/s unchanged', 'Daily eastward wind component'),
    'v_component_of_wind_10m': ('wind', 'm/s unchanged', 'Daily northward wind component')}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: '' if isinstance(value, float) and not math.isfinite(value) else value for key, value in row.items()})


def parse_day(value):
    try:
        return date.fromisoformat(str(value)[:10])
    except (ValueError, TypeError):
        return None


def numeric(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def convert(band, value):
    if 'temperature' in band:
        return value - 273.15
    if band == 'total_precipitation':
        return value * 1000.0
    if band in {'mean_sea_level_pressure', 'surface_pressure'}:
        return value / 100.0
    return value


def source_records(path, farmer, site, audit):
    with ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith('.json')]
        if len(names) != 1:
            raise ValueError(f'Expected one JSON file in {path}')
        records = json.loads(archive.read(names[0]))
    if not isinstance(records, list):
        raise ValueError(f'Expected a list in {path}')
    values = defaultdict(set)
    record_counts = Counter()
    for row in records:
        if not isinstance(row, dict) or not {'date', 'product', 'band', 'farmer_unique_id', 'site_id'}.issubset(row):
            raise ValueError(f'Unexpected ERA5 record schema in {path}')
        if str(row['farmer_unique_id']) != farmer or str(row['site_id']) != site:
            raise ValueError(f'ERA5 farmer or site mismatch in {path}')
        if row['product'] != 'ERA5':
            raise ValueError(f'Unexpected ERA5 product in {path}')
        band = row['band']
        if band not in RAW_BANDS:
            audit['unsupported_band_records'] += 1
            continue
        day = parse_day(row['date'])
        value = numeric(row.get('value'))
        if day is None or value is None:
            audit['invalid_date_or_value_records'] += 1
            continue
        values[(day, band)].add(convert(band, value))
        record_counts[(day, band)] += 1
    result = defaultdict(dict)
    for (day, band), candidates in values.items():
        if len(candidates) != 1:
            audit['conflicting_daily_band_records'] += 1
            continue
        result[day][band] = next(iter(candidates))
        if len(candidates) == 1:
            audit['identical_duplicate_records_collapsed'] += max(0, record_counts[(day, band)] - 1)
    return result, len(records), set(r.get('band') for r in records)


def build_feature_specs(window):
    specs = {}
    suffix = f'{window}d'
    specs[f'temperature_mean_{suffix}_c'] = ('mean_2m_air_temperature', 'mean')
    specs[f'temperature_min_{suffix}_c'] = ('minimum_2m_air_temperature', 'min')
    specs[f'temperature_max_{suffix}_c'] = ('maximum_2m_air_temperature', 'max')
    specs[f'dewpoint_mean_{suffix}_c'] = ('dewpoint_2m_temperature', 'mean')
    specs[f'precipitation_sum_{suffix}_mm'] = ('total_precipitation', 'sum')
    for band, label in [('mean_sea_level_pressure', 'mslp'), ('surface_pressure', 'surface_pressure')]:
        specs[f'{label}_mean_{suffix}_hpa'] = (band, 'mean')
        specs[f'{label}_min_{suffix}_hpa'] = (band, 'min')
        specs[f'{label}_max_{suffix}_hpa'] = (band, 'max')
    for band, label in [('u_component_of_wind_10m', 'wind_u'), ('v_component_of_wind_10m', 'wind_v')]:
        specs[f'{label}_mean_{suffix}_m_s'] = (band, 'mean')
        specs[f'{label}_min_{suffix}_m_s'] = (band, 'min')
        specs[f'{label}_max_{suffix}_m_s'] = (band, 'max')
    specs[f'wind_speed_from_daily_uv_mean_{suffix}_m_s'] = ('wind_speed_from_daily_uv', 'mean')
    specs[f'wind_speed_from_daily_uv_max_{suffix}_m_s'] = ('wind_speed_from_daily_uv', 'max')
    return specs

def adjust_pvalues(values, method):
    values=np.asarray(values,dtype=float)
    order=np.argsort(values)
    adjusted=np.empty(len(values),dtype=float)
    if method=='holm':
        running=0.0
        for rank,index in enumerate(order):
            running=max(running,min(1.0,(len(values)-rank)*values[index]))
            adjusted[index]=running
    elif method=='fdr_bh':
        running=1.0
        for rank in range(len(order)-1,-1,-1):
            index=order[rank]
            running=min(running,values[index]*len(values)/(rank+1))
            adjusted[index]=min(1.0,running)
    else:
        raise ValueError(method)
    return adjusted


def epsilon_squared(h, n, groups):
    if n <= groups:
        return 0.0
    return max(0.0, (h - groups + 1) / (n - groups))


def overlap_iqr(a, b):
    a1, a3 = np.quantile(a, [.25, .75])
    b1, b3 = np.quantile(b, [.25, .75])
    union = max(a3, b3) - min(a1, b1)
    if union <= 0:
        return 1.0
    return max(0.0, min(a3, b3) - max(a1, b1)) / union


def dunn(groups):
    values = np.concatenate(list(groups.values()))
    labels = np.concatenate([np.repeat(name, len(values)) for name, values in groups.items()])
    ranks = rankdata(values, method='average')
    n = len(values)
    ties = Counter(values)
    correction = sum(count ** 3 - count for count in ties.values()) / (12 * max(1, n - 1))
    variance = n * (n + 1) / 12 - correction
    output = []
    names = list(groups)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            r1, r2 = ranks[labels == first], ranks[labels == second]
            se = math.sqrt(max(variance * (1 / len(r1) + 1 / len(r2)), 1e-30))
            z = (r1.mean() - r2.mean()) / se
            u = mannwhitneyu(groups[first], groups[second], alternative='two-sided', method='asymptotic').statistic
            effect = 2 * float(u) / (len(groups[first]) * len(groups[second])) - 1
            output.append((first, second, len(groups[first]), len(groups[second]), float(z), float(2 * norm.sf(abs(z))), effect, overlap_iqr(groups[first], groups[second])))
    if output:
        adjusted = adjust_pvalues([row[3] for row in output], method='holm')
        output = [(*row, float(q)) for row, q in zip(output, adjusted)]
    return output


def describe_class(train, features):
    stats, tests, pairs = [], [], []
    for feature in features:
        groups = {label: np.array([float(r[feature]) for r in train if r['target_class'] == label and r.get(feature, '') != '']) for label in CLASSES}
        valid = {k: v for k, v in groups.items() if len(v)}
        for label, values in groups.items():
            stats.append(dict(feature=feature, target_class=label, count=len(values), mean=float(values.mean()) if len(values) else '', std=float(values.std(ddof=1)) if len(values) > 1 else '', median=float(np.median(values)) if len(values) else '', Q25=float(np.quantile(values, .25)) if len(values) else '', Q75=float(np.quantile(values, .75)) if len(values) else '', IQR=float(np.quantile(values, .75)-np.quantile(values, .25)) if len(values) else '', minimum=float(values.min()) if len(values) else '', maximum=float(values.max()) if len(values) else ''))
        h, p = kruskal(*valid.values()) if len(valid) >= 2 else (0.0, 1.0)
        n = sum(len(v) for v in valid.values())
        tests.append(dict(analysis_family='class', cohort='all_train_classes', feature=feature, group_count=len(valid), sample_count=n, Kruskal_Wallis_H=float(h), raw_p_value=float(p), epsilon_squared=epsilon_squared(float(h), n, len(valid))))
        if p < .05 and len(valid) >= 2:
            for a, b, n_a, n_b, z, raw, effect, ov, holm in dunn(valid):
                pairs.append(dict(analysis_family='class', cohort='all_train_classes', feature=feature, group_a=a, group_b=b, n_group_a=n_a, n_group_b=n_b, test='Dunn', statistic_z=z, rank_biserial_effect_size=effect, raw_p_value=raw, Holm_adjusted_p_value=holm, IQR_overlap_fraction=ov))
    return stats, tests, pairs


def run_extent(train, features):
    stats, tests, pairs = [], [], []
    eligible = [r for r in train if r['target_class'] in {'drought', 'weed'} and r.get('extent_group', '') != '']
    cohorts = [('damaged_classes_pooled', eligible)] + [(label, [r for r in eligible if r['target_class'] == label]) for label in ['drought', 'weed']]
    for cohort, rows in cohorts:
        for feature in features:
            rawgroups = defaultdict(list)
            for row in rows:
                if row.get(feature, '') != '':
                    rawgroups[row['extent_group']].append(float(row[feature]))
            groups = {k: np.array(v) for k, v in sorted(rawgroups.items(), key=lambda item: float(item[0])) if len(v) >= 5}
            for label, values in sorted(rawgroups.items(), key=lambda item: float(item[0])):
                arr = np.asarray(values, dtype=float)
                stats.append(dict(cohort=cohort, feature=feature, extent_group=label, count=len(arr), mean=float(arr.mean()), std=float(arr.std(ddof=1)) if len(arr)>1 else '', median=float(np.median(arr)), Q25=float(np.quantile(arr,.25)), Q75=float(np.quantile(arr,.75)), IQR=float(np.quantile(arr,.75)-np.quantile(arr,.25)), minimum=float(arr.min()), maximum=float(arr.max())))
            if len(groups) >= 2:
                h, p = kruskal(*groups.values())
                n = sum(len(v) for v in groups.values())
                valid_rows = [r for r in rows if r['extent_group'] in groups and r.get(feature, '') != '']
                rho, trend_p = spearmanr([float(r['extent_group']) for r in valid_rows], [float(r[feature]) for r in valid_rows])
                tests.append(dict(analysis_family='extent', cohort=cohort, feature=feature, group_count=len(groups), sample_count=n, excluded_groups=';'.join(k for k,v in rawgroups.items() if len(v)<5), Kruskal_Wallis_H=float(h), raw_p_value=float(p), epsilon_squared=epsilon_squared(float(h),n,len(groups)), ordered_extent_spearman_rho=float(rho), ordered_extent_raw_p_value=float(trend_p)))
                if p < .05:
                    for a,b,n_a,n_b,z,raw,effect,ov,holm in dunn(groups):
                        pairs.append(dict(analysis_family='extent',cohort=cohort,feature=feature,group_a=a,group_b=b,n_group_a=n_a,n_group_b=n_b,test='Dunn',statistic_z=z,rank_biserial_effect_size=effect,raw_p_value=raw,Holm_adjusted_p_value=holm,IQR_overlap_fraction=ov))
            else:
                tests.append(dict(analysis_family='extent', cohort=cohort, feature=feature, group_count=len(groups), sample_count=sum(len(v) for v in groups.values()), excluded_groups=';'.join(k for k,v in rawgroups.items() if len(v)<5), Kruskal_Wallis_H='', raw_p_value='', epsilon_squared='', ordered_extent_spearman_rho='', ordered_extent_raw_p_value=''))
    return stats, tests, pairs


def adjust_fdr(tests):
    for family in sorted(set((r['analysis_family'], r['cohort']) for r in tests)):
        selected = [r for r in tests if (r['analysis_family'], r['cohort']) == family and r.get('raw_p_value') not in ('', None)]
        if selected:
            q = adjust_pvalues([float(r['raw_p_value']) for r in selected], method='fdr_bh')
            for row, value in zip(selected, q):
                row['BH_FDR_q_value'] = float(value)
    for row in tests:
        row.setdefault('BH_FDR_q_value', '')
    for cohort in sorted(set(r.get('cohort') for r in tests if r['analysis_family']=='extent')):
        selected=[r for r in tests if r['analysis_family']=='extent' and r.get('cohort')==cohort and r.get('ordered_extent_raw_p_value') not in ('',None)]
        if selected:
            q=adjust_pvalues([float(r['ordered_extent_raw_p_value']) for r in selected],method='fdr_bh')
            for row,value in zip(selected,q):row['ordered_extent_BH_FDR_q_value']=float(value)
    for row in tests:row.setdefault('ordered_extent_BH_FDR_q_value','')


def svg_boxplot(path, groups, title, ylabel):
    width, height = 840, 430
    left, right, top, bottom = 100, 24, 50, 80
    flat = np.concatenate([np.asarray(v,dtype=float) for _,v in groups if len(v)])
    lo, hi = float(np.min(flat)), float(np.max(flat))
    if hi <= lo:
        hi = lo + 1.0
    def x(value):
        return left + (value-lo)/(hi-lo)*(width-left-right)
    ys = np.linspace(top+35,height-bottom-25,max(1,len(groups)))
    pieces=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>', f'<text x="{left}" y="28" font-family="Arial" font-size="16">{title}</text>']
    axis_y=height-bottom
    pieces.append(f'<line x1="{left}" y1="{axis_y}" x2="{width-right}" y2="{axis_y}" stroke="black"/>')
    for tick in np.linspace(lo,hi,5):
        tx=x(tick)
        pieces.append(f'<line x1="{tx:.1f}" y1="{axis_y}" x2="{tx:.1f}" y2="{axis_y+5}" stroke="black"/>')
        pieces.append(f'<text x="{tx:.1f}" y="{axis_y+22}" text-anchor="middle" font-family="Arial" font-size="10">{tick:.3g}</text>')
    for (label,values),y in zip(groups,ys):
        arr=np.asarray(values,dtype=float)
        if not len(arr): continue
        q1,med,q3=np.quantile(arr,[.25,.5,.75]);mn,mx=np.min(arr),np.max(arr)
        pieces.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{label}</text>')
        pieces.append(f'<line x1="{x(mn):.1f}" y1="{y:.1f}" x2="{x(mx):.1f}" y2="{y:.1f}" stroke="#333"/>')
        pieces.append(f'<line x1="{x(mn):.1f}" y1="{y-7:.1f}" x2="{x(mn):.1f}" y2="{y+7:.1f}" stroke="#333"/>')
        pieces.append(f'<line x1="{x(mx):.1f}" y1="{y-7:.1f}" x2="{x(mx):.1f}" y2="{y+7:.1f}" stroke="#333"/>')
        pieces.append(f'<rect x="{x(q1):.1f}" y="{y-11:.1f}" width="{max(1,x(q3)-x(q1)):.1f}" height="22" fill="#9ecae1" stroke="#2171b5"/>')
        pieces.append(f'<line x1="{x(med):.1f}" y1="{y-11:.1f}" x2="{x(med):.1f}" y2="{y+11:.1f}" stroke="#111" stroke-width="2"/>')
    pieces.append(f'<text x="{width/2}" y="{height-15}" text-anchor="middle" font-family="Arial" font-size="12">{ylabel}</text></svg>')
    path.write_text('\n'.join(pieces),encoding='utf-8')


def make_plots(train, features, class_dir, extent_dir):
    class_dir.mkdir()
    extent_dir.mkdir()
    for feature in features:
        groups=[(label,[float(r[feature]) for r in train if r['target_class']==label and r.get(feature,'')!='']) for label in CLASSES]
        svg_boxplot(class_dir/f'{feature}.svg',groups,feature,feature)
    damaged=[r for r in train if r['target_class'] in {'drought','weed'} and r.get('extent_group','')!='']
    for cohort,subset in [('damaged_pooled',damaged),('drought',[r for r in damaged if r['target_class']=='drought']),('weed',[r for r in damaged if r['target_class']=='weed'])]:
        for feature in features:
            categories=sorted({r['extent_group'] for r in subset if r.get(feature,'')!=''},key=float)
            groups=[(category,[float(r[feature]) for r in subset if r['extent_group']==category and r.get(feature,'')!='']) for category in categories]
            svg_boxplot(extent_dir/f'{cohort}_{feature}.svg',groups,f'{cohort} {feature}',feature)


def main(args):
    output = args.output
    if not output.exists():
        raise FileNotFoundError(f'Create the independent output directory before running: {output}')
    if any(output.iterdir()):
        raise FileExistsError('Output directory is not empty and will not be overwritten')
    master = read_csv(args.master)
    splits = read_csv(args.splits)
    file_index = read_csv(args.file_index)
    if len({r['filename'] for r in master}) != len(master) or len({r['filename'] for r in splits}) != len(splits):
        raise ValueError('Duplicate filename prevents safe alignment')
    split_by_name = {r['filename']: r['split'] for r in splits}
    if set(split_by_name.values()) != {'train','val','test'}:
        raise ValueError('Existing split assignments are missing expected partitions')
    assignments = [r for r in master if r['filename'] in split_by_name]
    if len(assignments) != len(splits):
        raise ValueError('Some split samples do not match the master table')
    train_rows = [r for r in assignments if split_by_name[r['filename']] == 'train']
    if not train_rows or any(not all(r.get(k) for k in ['farmer_unique_id','site_id','date']) for r in train_rows):
        raise ValueError('Cannot reliably identify train samples and source keys')
    if any(r.get('target_class') not in CLASSES for r in train_rows):
        raise ValueError('Train split includes missing or unsupported target classes')
    raw_map = {'G':'healthy','DR':'drought','WD':'weed'}
    file_by_key = {}
    for entry in file_index:
        key = (str(entry['farmer_unique_id']), str(entry['site_id']))
        if key in file_by_key:
            raise ValueError(f'Duplicate environment index key {key}')
        path = Path(entry['era5_files'])
        if not path.is_file():
            continue
        expected = f'{key[0]}_{key[1]}_ERA5.zip'
        if path.name != expected:
            raise ValueError(f'ERA5 filename does not match indexed farmer/site: {path}')
        file_by_key[key] = path
    for r in train_rows:
        raw = json.loads(Path(r['label_relpath']).read_text(encoding='utf-8-sig'))
        matches = [item for item in raw if item.get('filename') == r['filename']]
        if len(matches) != 1:
            raise ValueError(f'Raw label match is ambiguous for {r["filename"]}')
        item = matches[0]
        if any(str(item.get(k,'')) != str(r.get(col,'')) for k,col in [('farmer_unique_id','farmer_unique_id'),('site_id','site_id'),('damage','damage_raw'),('extent','extent_raw'),('growth_stage','growth_stage')]):
            raise ValueError(f'Raw manual metadata mismatch for {r["filename"]}')
        if parse_day(item.get('date')) != parse_day(r['date']) or raw_map.get(str(item.get('damage'))) != r['target_class']:
            raise ValueError(f'Raw label date or class mismatch for {r["filename"]}')
    matched_archive_count=len({(str(r['farmer_unique_id']),str(r['site_id'])) for r in master if (str(r['farmer_unique_id']),str(r['site_id'])) in file_by_key})
    new_rows = []
    daily_cache = OrderedDict()
    archive_bands = Counter()
    audit = Counter()
    hash_sources = {}
    for path in [args.master, args.splits, args.file_index]:
        hash_sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for row in master:
        split = split_by_name.get(row['filename'], '')
        date_value = parse_day(row['date'])
        key = (str(row['farmer_unique_id']), str(row['site_id']))
        source_path = file_by_key.get(key)
        extended = dict(row)
        extended['existing_split'] = split
        extended['era5_match_status'] = ''
        extent_value = numeric(row.get('extent_raw'))
        extended['extent_group'] = str(int(extent_value)) if row.get('target_class') in {'drought','weed'} and extent_value is not None else ''
        for window in [10, 30]:
            for band in RAW_BANDS:
                extended[f'era5_valid_days_{band}_{window}d'] = 0
        specs_by_window = {window: build_feature_specs(window) for window in [10,30]}
        for window in [10,30]:
            for feature in specs_by_window[window]:
                extended[f'era5_{feature}'] = ''
        if not row.get('farmer_unique_id') or not row.get('site_id'):
            extended['era5_match_status'] = 'missing_farmer_or_site'
            audit['missing_farmer_or_site'] += 1
        elif not date_value:
            extended['era5_match_status'] = 'invalid_image_date'
            audit['invalid_image_date'] += 1
        elif source_path is None:
            extended['era5_match_status'] = 'missing_index_or_archive'
            audit['missing_index_or_archive'] += 1
        else:
            if key not in daily_cache:
                digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
                hash_sources[str(source_path)] = digest
                daily_cache[key], record_count, bands = source_records(source_path, key[0], key[1], audit)
                archive_bands.update(bands)
                audit['archives_read'] += 1
                audit['source_records'] += record_count
                if len(daily_cache) > 12:
                    daily_cache.popitem(last=False)
            else:
                daily_cache.move_to_end(key)
            daily = daily_cache[key]
            band_days = {}
            for window in [10,30]:
                start = date_value - timedelta(days=window)
                dates = [start + timedelta(days=i) for i in range(window)]
                window_values = defaultdict(list)
                speed_values = []
                for day in dates:
                    values = daily.get(day,{})
                    for band in RAW_BANDS:
                        if band in values:
                            window_values[band].append(values[band])
                    if 'u_component_of_wind_10m' in values and 'v_component_of_wind_10m' in values:
                        speed_values.append(math.hypot(values['u_component_of_wind_10m'], values['v_component_of_wind_10m']))
                for band in RAW_BANDS:
                    extended[f'era5_valid_days_{band}_{window}d'] = len(window_values[band])
                    audit[f'{window}d_valid_band_days_{band}'] += len(window_values[band])
                for feature,(band,operation) in specs_by_window[window].items():
                    values = speed_values if band == 'wind_speed_from_daily_uv' else window_values[band]
                    expected_days = window
                    if len(values) < expected_days:
                        continue
                    if operation == 'mean': value = float(np.mean(values))
                    elif operation == 'min': value = float(np.min(values))
                    elif operation == 'max': value = float(np.max(values))
                    else: value = float(np.sum(values))
                    extended[f'era5_{feature}'] = value
                audit[f'{window}d_samples_with_any_values'] += int(any(window_values.values()))
            all30 = [extended[f'era5_valid_days_{band}_30d'] for band in RAW_BANDS]
            extended['era5_match_status'] = 'complete_30d' if all(count == 30 for count in all30) else 'partial_30d'
            audit['matched_rows'] += 1
        new_rows.append(extended)
    if [r['filename'] for r in new_rows] != [r['filename'] for r in master]:
        raise AssertionError('Master row order changed')
    train_names = {r['filename'] for r in train_rows}
    train_enriched = [r for r in new_rows if r['filename'] in train_names]
    if len(train_enriched) != len(train_rows) or any(r['existing_split'] != 'train' for r in train_enriched):
        raise ValueError('Train extraction alignment failed')
    specs_by_window = {window: build_feature_specs(window) for window in [10,30]}
    features = [f'era5_{feature}' for window in [10,30] for feature in specs_by_window[window]]
    class_stats, class_tests, class_pairs = describe_class(train_enriched, features)
    extent_stats, extent_tests, extent_pairs = run_extent(train_enriched, features)
    all_tests = class_tests + extent_tests
    adjust_fdr(all_tests)
    pairs = class_pairs + extent_pairs
    for row in pairs:
        if row['analysis_family'] == 'class':
            match = next((t for t in class_tests if t['feature']==row['feature']),None)
        else:
            match = next((t for t in extent_tests if t['cohort']==row['cohort'] and t['feature']==row['feature']),None)
        row['overall_BH_FDR_q_value'] = match.get('BH_FDR_q_value','') if match else ''
    write_csv(output/'era5_enriched_samples.csv', new_rows)
    write_csv(output/'era5_class_statistics.csv', class_stats)
    write_csv(output/'era5_class_tests.csv', class_tests)
    write_csv(output/'era5_extent_statistics.csv', extent_stats)
    write_csv(output/'era5_extent_tests.csv', extent_tests)
    write_csv(output/'era5_pairwise_tests.csv', pairs)
    missing = []
    for feature in features:
        for split in ['train','val','test','unassigned']:
            subset = [r for r in new_rows if (r['existing_split'] or 'unassigned') == split]
            complete_count = sum(r.get(feature,'') != '' for r in subset)
            missing.append(dict(feature=feature,split=split,sample_count=len(subset),available_count=complete_count,missing_count=len(subset)-complete_count,availability_fraction=complete_count/len(subset) if subset else ''))
    write_csv(output/'era5_missingness_report.csv', missing)
    inventory=[]
    for band,(kind,conversion,rule) in RAW_BANDS.items():
        output_names=';'.join(f'era5_{name}' for window in [10,30] for name,(b,op) in specs_by_window[window].items() if b==band)
        inventory.append(dict(raw_band=band,source_product='ERA5',supported_in_archives=band in archive_bands,archive_count=matched_archive_count,quantity=kind,source_unit={'temperature':'K','precipitation':'m water equivalent','pressure':'Pa','wind':'m/s'}[kind],conversion=conversion,derived_rule=rule,output_features=output_names))
    inventory.append(dict(raw_band='derived_daily_wind_speed',source_product='ERA5',supported_in_archives='u_component_of_wind_10m' in archive_bands and 'v_component_of_wind_10m' in archive_bands,archive_count=matched_archive_count,quantity='wind speed',source_unit='m/s',conversion='none',derived_rule='sqrt(u_daily_mean squared plus v_daily_mean squared then summarize daily magnitudes',output_features='wind_speed_from_daily_uv_mean_*;wind_speed_from_daily_uv_max_*'))
    write_csv(output/'era5_variable_inventory.csv',inventory)
    make_plots(train_enriched,features,output/'era5_class_distributions',output/'era5_extent_distributions')
    for path,digest in hash_sources.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:
            raise AssertionError(f'Source changed while processing {path}')
    metadata=dict(source_hashes=hash_sources,master_rows=len(master),split_assignments=len(splits),split_counts=dict(Counter(r['split'] for r in splits)),train_samples=len(train_enriched),train_classes=dict(Counter(r['target_class'] for r in train_enriched)),extent_values_train=dict(Counter(r['extent_group'] for r in train_enriched if r['target_class'] in {'drought','weed'})),raw_damage_to_class=raw_map,raw_label_rows_verified=len(train_rows),match_and_missing_audit=dict(audit),archive_band_names=sorted(archive_bands),analysis_split='train only',validation_test_used_for_analysis=False,models_trained=False,master_order_preserved=True)
    with (output/'processing_metadata.json').open('x',encoding='utf-8') as handle:
        json.dump(metadata,handle,indent=2)
    print(json.dumps({key:value for key,value in metadata.items() if key!='source_hashes'},indent=2))
    print('CLASS TESTS',json.dumps(sorted(class_tests,key=lambda r:float(r['BH_FDR_q_value']))[:10],indent=2))
    print('EXTENT TESTS',json.dumps(sorted([r for r in extent_tests if r.get('raw_p_value') not in ('',None)],key=lambda r:float(r['BH_FDR_q_value']))[:10],indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--master',type=Path,default=Path('processed/master_table_multimodal.csv'))
    parser.add_argument('--splits',type=Path,default=Path('processed/split_assignments.csv'))
    parser.add_argument('--file-index',type=Path,default=Path('processed/environment_file_index.csv'))
    parser.add_argument('--output',type=Path,default=Path('analysis/era5_integration_statistics/outputs'))
    main(parser.parse_args())
