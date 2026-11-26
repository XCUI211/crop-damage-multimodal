import csv
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

ROOT = Path('analysis/environmental_statistics')
OUT = ROOT / 'train_only'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    protected = {p.name: digest(p) for p in ROOT.iterdir() if p.is_file()}
    gate = {}
    for window in ['short', 'long']:
        source = ROOT / f'{window}_window_environment.csv'
        destination = OUT / source.name
        counts = Counter()
        with source.open(encoding='utf-8-sig', newline='') as src, destination.open('x', encoding='utf-8', newline='') as dst:
            reader = csv.DictReader(src)
            writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                split = row['split']
                counts[split] += 1
                if split != 'train':
                    continue
                writer.writerow(row)
        gate[window] = dict(input_rows=sum(counts.values()), included_train=counts['train'],
                            excluded_by_split={k: n for k, n in counts.items() if k != 'train'})
    spec = importlib.util.spec_from_file_location('original_screening', ROOT / 'statistical_screening.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for window in ['short', 'long']:
        assert all(r['split'] == 'train' for r in module.read(OUT / f'{window}_window_environment.csv'))
    module.main(OUT)
    old = {(r['window'], r['feature']): r for r in module.read(ROOT / 'environmental_feature_screening.csv')}
    current = module.read(OUT / 'environmental_feature_screening.csv')
    comparison = []
    for r in current:
        previous = old[(r['window'], r['feature'])]
        comparison.append(dict(window=r['window'], feature=r['feature'], all_splits_mi=float(previous['mutual_information']),
                               train_only_mi=float(r['mutual_information']),
                               train_minus_all_mi=float(r['mutual_information']) - float(previous['mutual_information'])))
    module.write(OUT / 'comparison_with_all_splits_mi.csv', comparison)
    sar_old = {(r['feature'], r['target_class']): r for r in module.read(ROOT / 'long_window_descriptive_statistics.csv')}
    sar_current = [r for r in module.read(OUT / 'long_window_descriptive_statistics.csv') if r['feature'].startswith('sar')]
    sar_comparison = []
    for r in sar_current:
        row = dict(feature=r['feature'], target_class=r['target_class'])
        for k in ['count', 'mean', 'standard_deviation', 'median', 'percentile_25', 'percentile_75', 'minimum', 'maximum']:
            row['all_splits_' + k] = sar_old[(r['feature'], r['target_class'])][k]
            row['train_only_' + k] = r[k]
        sar_comparison.append(row)
    module.write(OUT / 'comparison_with_all_splits_sar.csv', sar_comparison)
    report_path = OUT / 'statistical_screening_summary.md'
    text = report_path.read_text(encoding='utf-8')
    old_scope = 'This is descriptive analysis of all existing splits. No classifiers, plots, feature selection or changes to original tables were made. Test rows are included only in these descriptive and association summaries. These rankings must not be used to tune or select models while treating the same test split as untouched.'
    new_scope = 'This analysis uses TRAIN rows only. Validation and test rows were excluded before descriptive statistics, feature engineering, tests, mutual information, ranking and matching. The original statistical functions and feature definitions are reused unchanged. No model was trained and no existing source or all splits analysis file was modified. Previously saved all splits summary numbers are read only for the requested comparison; they are not inputs to the train only calculations.'
    assert old_scope in text
    text = text.replace(old_scope, new_scope).replace('analysis/environmental_statistics/statistical_screening.py', 'analysis/environmental_statistics/train_only/run_train_only.py')
    text = text.replace('No rows were omitted from the input tables.', 'No training rows were omitted after the split filter.')
    text += '\n## Split filter audit\n\n'
    for window, counts in gate.items():
        text += f'- {window}: {counts["input_rows"]} original rows; {counts["included_train"]} retained training rows; exclusions by split: {counts["excluded_by_split"]}.\n'
    text += '\n## Comparison with the saved all splits analysis\n\n| Window | Feature | All splits MI | Train only MI |\n|---|---|---:|---:|\n'
    for r in comparison:
        text += f'| {r["window"]} | {r["feature"]} | {r["all_splits_mi"]:.6f} | {r["train_only_mi"]:.6f} |\n'
    text += '\nDetailed SAR comparisons are saved in comparison_with_all_splits_sar.csv. MI differences can reflect changed sample composition and sample size. This restricted rerun does not undo earlier access to all splits summaries.\n'
    report_path.write_text(text, encoding='utf-8')
    metadata_path = OUT / 'statistical_screening_metadata.json'
    metadata = json.loads(metadata_path.read_text())
    metadata.update(scope='Train split only', split_filter_applied_before_all_calculations=True,
                    split_filter_audit=gate, original_script_sha256=protected['statistical_screening.py'],
                    original_source_sha256={k: v for k, v in protected.items() if k.endswith('_window_environment.csv')},
                    comparison_uses_existing_aggregate_reports_only=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    assert all(digest(ROOT / name) == sha for name, sha in protected.items())
    with (OUT / 'source_preservation_audit.json').open('x', encoding='utf-8') as handle:
        json.dump(dict(all_existing_parent_files_unchanged=True, original_sha256=protected), handle, indent=2)
    print('TRAIN_FILTER ' + json.dumps(gate))
    print('TRAIN_MI_COMPARISON ' + json.dumps(comparison))
    print('TRAIN_SAR ' + json.dumps(sar_current))


if __name__ == '__main__':
    main()
