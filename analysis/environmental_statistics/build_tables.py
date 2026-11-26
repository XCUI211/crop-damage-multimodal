import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from zipfile import ZipFile

META = ['filename', 'target_class', 'farmer_unique_id', 'site_id', 'image_date', 'split']
CLASSES = ['healthy', 'drought', 'weed']


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, fields, rows):
    with path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parsed_date(value):
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def collapse(values):
    unique = set(values)
    if not unique:
        return None, 'missing'
    if len(unique) > 1:
        return None, 'conflicting_duplicate'
    return next(iter(unique)), ''


def weather_fields(days):
    return [f'{kind}_d{offset}' for kind in ['temp', 'rain'] for offset in range(days, 0, -1)]


def sar_fields(count):
    return [f'sar{i}_{field}' for i in range(1, count + 1) for field in ['vv', 'vh', 'date', 'gap_days']]


def main(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    names = ['short_window_environment.csv', 'long_window_environment.csv',
             'short_window_summary.csv', 'long_window_summary.csv',
             'short_window_exclusions.csv', 'long_window_exclusions.csv',
             'exclusion_reason_counts.csv', 'source_manifest.csv', 'construction_report.json']
    if any((output / name).exists() for name in names):
        raise FileExistsError('Analysis outputs already exist and will not be overwritten')
    manifest = []
    source_stats = {}
    audit = Counter()

    def record_source(path, role):
        exists = path.is_file()
        stat = path.stat() if exists else None
        manifest.append({'path': path.as_posix(), 'role': role, 'exists': exists,
                         'bytes': stat.st_size if stat else '',
                         'sha256': hashlib.sha256(path.read_bytes()).hexdigest() if exists else ''})
        if stat:
            source_stats[path] = (stat.st_size, stat.st_mtime_ns)
        return exists

    record_source(args.samples, 'reference_samples')
    record_source(args.weather, 'existing_ten_day_weather')
    samples = read_csv(args.samples)
    daily = read_csv(args.weather)
    required = {'filename', 'target_class', 'farmer_unique_id', 'site_id', 'date'}
    if not samples or not required.issubset(samples[0]):
        raise ValueError('Reference sample columns missing')
    if len({r['filename'] for r in samples}) != len(samples):
        raise ValueError('Duplicate reference image identifiers')
    required_daily = {'filename', 'farmer_unique_id', 'site_id', 'image_date', 'weather_date',
                      'day_offset', 'temperature', 'rainfall', 'failure_reason'}
    if not daily or not required_daily.issubset(daily[0]):
        raise ValueError('Prepared weather columns missing')
    reference_ids = {r['filename'] for r in samples}
    if any(r['filename'] not in reference_ids for r in daily):
        raise ValueError('Prepared weather contains images outside the reference list')
    daily_by_image = defaultdict(list)
    for r in daily:
        daily_by_image[r['filename']].append(r)
    del daily
    grouped = defaultdict(list)
    for sample in samples:
        grouped[(sample['farmer_unique_id'], sample['site_id'])].append(sample)
    included = {'short': [], 'long': []}
    excluded = {'short': [], 'long': []}
    completeness = {'short': [], 'long': []}

    def load_source(key, kind):
        farmer, site = key
        suffix = {'era5': 'ERA5', 'tamsat': 'TAMSAT', 'sentinel': 'S2_R'}[kind]
        path = args.raw_root / 'ancillary_data' / kind / f'{farmer}_{site}_{suffix}.zip'
        if not record_source(path, kind):
            audit[kind + '_missing_files'] += 1
            return {}, 'missing_' + kind + '_file'
        with ZipFile(path) as archive:
            members = [n for n in archive.namelist() if n.lower().endswith('.json')]
            if len(members) != 1:
                raise ValueError(f'Expected one JSON member in {path}')
            data = json.loads(archive.read(members[0]))
        if not isinstance(data, list):
            raise ValueError(f'Expected JSON list in {path}')
        values = defaultdict(lambda: defaultdict(list))
        for r in data:
            fields = {'date', 'product', 'farmer_unique_id', 'site_id'}
            if kind != 'tamsat':
                fields.add('band')
            if not isinstance(r, dict) or not fields.issubset(r):
                raise ValueError(f'Invalid source schema in {path}')
            if (str(r['farmer_unique_id']), str(r['site_id'])) != key:
                raise ValueError(f'Farmer or site mismatch in {path}')
            expected = {'era5': 'ERA5', 'tamsat': 'TAMSAT', 'sentinel': 'COPERNICUS/S1_GRD'}[kind]
            if r['product'] != expected:
                raise ValueError(f'Unexpected product in {path}')
            band = r.get('band', 'rain')
            if kind == 'era5' and band != 'mean_2m_air_temperature':
                continue
            if kind == 'sentinel' and band not in {'VV', 'VH'}:
                continue
            day, value = parsed_date(r['date']), number(r.get('value'))
            if day is None or value is None:
                audit[kind + '_invalid_date_or_value_records'] += 1
                continue
            values[day][band].append(value)
        result = {}
        for day, bands in values.items():
            expected_bands = ['VV', 'VH'] if kind == 'sentinel' else ['mean_2m_air_temperature' if kind == 'era5' else 'rain']
            resolved = [collapse(bands.get(b, [])) for b in expected_bands]
            for b in expected_bands:
                audit[kind + '_identical_duplicate_extra_records'] += max(0, len(bands.get(b, [])) - len(set(bands.get(b, []))))
            if kind == 'sentinel':
                if any(reason for value, reason in resolved):
                    audit['sentinel_invalid_observation_dates'] += 1
                    continue
                result[day] = tuple(value for value, reason in resolved)
            else:
                result[day] = resolved[0]
        return result, ''

    for index, (key, group) in enumerate(grouped.items(), 1):
        temperature, temp_failure = load_source(key, 'era5')
        rainfall, rain_failure = load_source(key, 'tamsat')
        sar, sar_failure = load_source(key, 'sentinel')
        sar_dates = sorted(sar, reverse=True)
        for sample in group:
            meta = {field: sample.get(field, '') for field in META}
            meta['image_date'] = sample['date']
            image_date = parsed_date(sample['date'])
            common = []
            if sample['target_class'] not in CLASSES:
                common.append('ineligible_target_class')
            if not all(sample[k] for k in ['filename', 'farmer_unique_id', 'site_id']):
                common.append('missing_identifier')
            if image_date is None:
                common.append('invalid_image_date')
            recent = [day for day in sar_dates if image_date and day < image_date][:3]
            for window, days, count in [('short', 10, 1), ('long', 30, 3)]:
                reasons = list(common)
                row = dict(meta)
                weather_reasons = set()
                temp_days = rain_days = 0
                if image_date:
                    if window == 'short':
                        weather_rows = daily_by_image[sample['filename']]
                        offsets = defaultdict(list)
                        for item in weather_rows:
                            try:
                                offset = int(item['day_offset'])
                            except ValueError:
                                weather_reasons.add('invalid_prepared_day_offset')
                                continue
                            offsets[offset].append(item)
                        if len(weather_rows) != 10 or set(offsets) != set(range(1, 11)):
                            weather_reasons.add('incomplete_prepared_ten_day_grid')
                        for offset in range(10, 0, -1):
                            items = offsets.get(offset, [])
                            if len(items) != 1:
                                weather_reasons.add('missing_or_duplicate_prepared_day')
                                continue
                            item = items[0]
                            day = image_date - timedelta(days=offset)
                            if any(item[k] != meta[k] for k in ['farmer_unique_id', 'site_id', 'image_date']):
                                weather_reasons.add('prepared_weather_metadata_mismatch')
                            if 'split' in item and item['split'] != meta['split']:
                                weather_reasons.add('prepared_weather_split_mismatch')
                            if parsed_date(item['weather_date']) != day:
                                weather_reasons.add('prepared_weather_date_mismatch')
                            if item['failure_reason']:
                                weather_reasons.add('prepared_weather_failure_flag')
                            for kind, field, original in [('temp', 'temperature', temperature), ('rain', 'rainfall', rainfall)]:
                                value = number(item[field])
                                if value is None:
                                    weather_reasons.add('missing_or_invalid_' + field)
                                else:
                                    row[f'{kind}_d{offset}'] = value
                                    temp_days += kind == 'temp'
                                    rain_days += kind == 'rain'
                                    raw_value, raw_reason = original.get(day, (None, 'missing'))
                                    if not raw_reason and raw_value != value:
                                        raise ValueError(f'Prepared and raw weather disagree for {sample["filename"]} {day}')
                                    if not raw_reason:
                                        audit['prepared_daily_values_verified_against_raw'] += 1
                    else:
                        weather_reasons.update(x for x in [temp_failure, rain_failure] if x)
                        for offset in range(30, 0, -1):
                            day = image_date - timedelta(days=offset)
                            for kind, original in [('temp', temperature), ('rain', rainfall)]:
                                value, reason = original.get(day, (None, 'missing'))
                                if reason:
                                    weather_reasons.add(kind + '_' + reason + '_daily_observation')
                                else:
                                    row[f'{kind}_d{offset}'] = value
                                    temp_days += kind == 'temp'
                                    rain_days += kind == 'rain'
                else:
                    weather_reasons.add('invalid_image_date')
                reasons.extend(sorted(weather_reasons))
                sar_complete = len(recent) >= count
                if sar_failure:
                    reasons.append(sar_failure)
                if not sar_complete:
                    reasons.append(f'fewer_than_{count}_valid_prior_sar_observations')
                if sar_complete:
                    for i, day in enumerate(recent[:count], 1):
                        row.update({f'sar{i}_vv': sar[day][0], f'sar{i}_vh': sar[day][1],
                                    f'sar{i}_date': day.isoformat(), f'sar{i}_gap_days': (image_date - day).days})
                reasons = sorted(set(reasons))
                completeness[window].append({'target_class': meta['target_class'], 'weather_complete': not weather_reasons,
                                              'sar_complete': sar_complete and not sar_failure})
                if reasons:
                    excluded[window].append({**meta, 'exclusion_reasons': ';'.join(reasons),
                                             'valid_temperature_days': temp_days, 'valid_rainfall_days': rain_days,
                                             'valid_prior_sar_observations_capped_at_three': len(recent)})
                else:
                    assert all(field in row for field in META + weather_fields(days) + sar_fields(count))
                    included[window].append(row)
        if index % 250 == 0:
            print(f'Processed {index} of {len(grouped)} farmer site groups', flush=True)

    order = {r['filename']: i for i, r in enumerate(samples)}
    reason_rows = []
    report = {'reference_samples': len(samples), 'source_files': len(manifest),
              'reference_class_counts': dict(Counter(r['target_class'] for r in samples)),
              'reference_split_counts': dict(Counter(r.get('split', '') for r in samples)),
              'test_model_evaluations': 0, 'source_observation_audit': dict(audit), 'tables': {}}
    for window, days, count in [('short', 10, 1), ('long', 30, 3)]:
        keep = sorted(included[window], key=lambda r: order[r['filename']])
        drop = sorted(excluded[window], key=lambda r: order[r['filename']])
        assert len(keep) + len(drop) == len(samples)
        write_csv(output / f'{window}_window_environment.csv', META + weather_fields(days) + sar_fields(count), keep)
        exclusion_fields = META + ['exclusion_reasons', 'valid_temperature_days', 'valid_rainfall_days',
                                   'valid_prior_sar_observations_capped_at_three']
        write_csv(output / f'{window}_window_exclusions.csv', exclusion_fields, drop)
        summaries = []
        for label in ['ALL'] + sorted(set(CLASSES) | {r['target_class'] for r in samples}):
            selected = [r for r in keep if label == 'ALL' or r['target_class'] == label]
            original = [r for r in samples if label == 'ALL' or r['target_class'] == label]
            comp = [r for r in completeness[window] if label == 'ALL' or r['target_class'] == label]
            summaries.append({'target_class': label, 'reference_sample_count': len(original),
                              'included_sample_count': len(selected), 'excluded_sample_count': len(original) - len(selected),
                              'unique_farmers_included': len({r['farmer_unique_id'] for r in selected}),
                              'weather_complete_count': sum(r['weather_complete'] for r in comp),
                              'sar_complete_count': sum(r['sar_complete'] for r in comp),
                              'required_weather_days': days, 'required_sar_observations': count})
        write_csv(output / f'{window}_window_summary.csv', list(summaries[0]), summaries)
        counts = Counter(reason for r in drop for reason in r['exclusion_reasons'].split(';'))
        reason_rows.extend({'window': window, 'reason': reason, 'excluded_image_count': n}
                           for reason, n in sorted(counts.items()))
        report['tables'][window] = {'output_path': (output / f'{window}_window_environment.csv').as_posix(),
                                   'row_count': len(keep), 'excluded_count': len(drop), 'exclusion_reason_counts': dict(counts),
                                   'class_summary': summaries, 'split_counts': dict(Counter(r['split'] for r in keep))}
    write_csv(output / 'exclusion_reason_counts.csv', ['window', 'reason', 'excluded_image_count'], reason_rows)
    write_csv(output / 'source_manifest.csv', ['path', 'role', 'exists', 'bytes', 'sha256'], manifest)
    for path, expected in source_stats.items():
        stat = path.stat()
        assert (stat.st_size, stat.st_mtime_ns) == expected, f'Source changed during construction: {path}'
    report['sources_unchanged_size_and_mtime'] = True
    with (output / 'construction_report.json').open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Environmental analysis table construction only')
    parser.add_argument('--samples', type=Path, default=Path('processed/sample.csv'))
    parser.add_argument('--weather', type=Path, default=Path('processed/weather_daily.csv'))
    parser.add_argument('--raw-root', type=Path, default=Path('raw/EotG_data_final.tar/EotG_data_final_no_git'))
    parser.add_argument('--output', type=Path, default=Path('analysis/environmental_statistics'))
    main(parser.parse_args())
