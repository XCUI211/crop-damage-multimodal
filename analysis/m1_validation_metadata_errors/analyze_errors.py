import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

SOURCE = Path('results/mlp_multimodal_preliminary')
RAW = Path('raw/EotG_data_final.tar/EotG_data_final_no_git/labels')
OUTPUT = Path('analysis/m1_validation_metadata_errors')
LABELS = ['healthy', 'drought', 'weed']
FIELDS = {'damage_raw': 'damage', 'extent_raw': 'extent', 'growth_stage': 'growth_stage'}
GROUPS = ['Weed_to_Healthy', 'Healthy_to_Weed', 'Correct_Weed', 'Correct_Healthy']
GROUP_MAP = {(2, 0): GROUPS[0], (0, 2): GROUPS[1], (2, 2): GROUPS[2], (0, 0): GROUPS[3]}


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write(name, rows):
    with (OUTPUT / name).open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def value(raw):
    if raw is None or (isinstance(raw, float) and not math.isfinite(raw)):
        return ''
    if isinstance(raw, str) and raw.strip().lower() in {'', 'na', 'nan', 'null', 'none'}:
        return ''
    assert isinstance(raw, (str, int, float)), 'Unexpected metadata type'
    return str(raw)


def main():
    prediction_path = SOURCE / 'validation_predictions_matched_image_only.csv'
    sample_path = SOURCE / 'matched_val_samples.csv'
    source_hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [prediction_path, sample_path]}
    predictions = read(prediction_path)
    samples = read(sample_path)
    assert all(r['split'] == 'val' for r in predictions + samples)
    indexed = {r['filename']: r for r in samples}
    assert len(indexed) == len(samples) == len(predictions)
    assert {r['filename'] for r in predictions} == set(indexed)
    joined, raw_sources = [], []
    for pred in predictions:
        name = pred['filename']
        sample = indexed[name]
        truth, predicted = int(pred['true_label']), int(pred['predicted_label'])
        assert LABELS[truth] == sample['target_class']
        assert pred['farmer_unique_id'] == sample['farmer_unique_id']
        path = RAW / (Path(name).stem + '.json')
        metadata, status = {}, 'missing_label_file'
        if path.is_file():
            payload = path.read_bytes()
            raw_sources.append(dict(path=str(path), sha256=hashlib.sha256(payload).hexdigest()))
            data = json.loads(payload)
            assert isinstance(data, list)
            candidates = [r for r in data if r.get('filename') == name]
            assert len(candidates) == 1, f'Ambiguous original metadata for {name}'
            metadata, status = candidates[0], 'matched'
            assert str(metadata['farmer_unique_id']) == sample['farmer_unique_id']
            assert str(metadata['site_id']) == sample['site_id']
            if value(metadata.get('damage')):
                assert metadata['damage'] == {'healthy': 'G', 'drought': 'DR', 'weed': 'WD'}[LABELS[truth]]
        joined.append(dict(filename=name, split='val', farmer_unique_id=sample['farmer_unique_id'], site_id=sample['site_id'],
                           true_label=truth, predicted_label=predicted, true_class=LABELS[truth], predicted_class=LABELS[predicted],
                           **{field: value(metadata.get(raw)) for field, raw in FIELDS.items()},
                           prediction_group=GROUP_MAP.get((truth, predicted), 'Other'), metadata_status=status))
    write('validation_error_metadata.csv', joined)
    write('original_metadata_sources.csv', raw_sources)
    missingness = []
    for field in FIELDS:
        for group in ['ALL_VALIDATION'] + GROUPS:
            subset = joined if group == 'ALL_VALIDATION' else [r for r in joined if r['prediction_group'] == group]
            available = sum(r[field] != '' for r in subset)
            missingness.append(dict(variable=field, prediction_group=group, total_samples=len(subset),
                                    available_count=available, missing_count=len(subset) - available))
    write('metadata_missingness.csv', missingness)
    tables = {}
    for field, filename in [('extent_raw', 'error_by_extent.csv'), ('growth_stage', 'error_by_growth_stage.csv'), ('damage_raw', 'error_by_damage_raw.csv')]:
        categories = sorted({r[field] for r in joined if r[field]}, key=lambda x: (float(x) if field == 'extent_raw' else x))
        categories += ['']
        table = []
        for category in categories:
            subset = [r for r in joined if r[field] == category]
            entry = dict(variable=field, category=category if category else '__MISSING__', value_available=bool(category),
                         all_validation_count=len(subset))
            for group in GROUPS:
                count = sum(r['prediction_group'] == group for r in subset)
                available = sum(r['prediction_group'] == group and r[field] != '' for r in joined)
                entry[group + '_count'] = count
                entry[group + '_proportion_of_available_group'] = count / available if category and available else ''
            weed = [r for r in subset if r['true_label'] == 2]
            healthy = [r for r in subset if r['true_label'] == 0]
            entry.update(true_weed_count=len(weed), true_healthy_count=len(healthy))
            if field in ['extent_raw', 'growth_stage']:
                entry['Weed_to_Healthy_error_rate'] = sum(r['predicted_label'] == 0 for r in weed) / len(weed) if category and weed else ''
            if field == 'growth_stage':
                entry['Healthy_to_Weed_error_rate'] = sum(r['predicted_label'] == 2 for r in healthy) / len(healthy) if category and healthy else ''
            table.append(entry)
        write(filename, table)
        tables[field] = table
    for path, sha in source_hashes.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha
    audit = dict(m1='first version matched_image_only', validation_samples=len(joined),
                 groups=dict(Counter(r['prediction_group'] for r in joined)), metadata_missingness=missingness,
                 source_hashes=source_hashes, source_metadata='Original manual damage extent and growth_stage fields in per image JSON',
                 missing_policy='Per variable availability; no global exclusion and no imputation; zero is an available extent value',
                 rate_denominator='All true class samples with the given available metadata category including predictions into the third class',
                 test_data_used=False, model_training=False)
    with (OUTPUT / 'analysis_metadata.json').open('x', encoding='utf-8') as handle:
        json.dump(audit, handle, indent=2)
    print(json.dumps(dict(groups=audit['groups'], missingness=missingness, extent=tables['extent_raw'], growth_stage=tables['growth_stage']), indent=2))


if __name__ == '__main__':
    main()
