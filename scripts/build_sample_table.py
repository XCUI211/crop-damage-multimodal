import argparse
import csv
from collections import Counter
from pathlib import Path

KEPT_CLASSES = ('healthy', 'drought', 'weed')
KEPT_CROP = 'maize'


def read_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames), list(reader)


def exclusion_reason(row):
    if row['primary_common_sample'] != 'True':
        return 'not_primary_common_sample'
    if row['crop_name'] != KEPT_CROP:
        return 'crop_not_' + KEPT_CROP
    if row['target_class'] not in KEPT_CLASSES:
        return 'target_class_not_in_healthy_drought_weed'
    return ''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    master_path = args.root / 'processed' / 'master_table_multimodal.csv'
    output_path = args.output or args.root / 'processed' / 'sample.csv'
    if output_path.exists():
        raise FileExistsError(f'refusing to overwrite {output_path}')
    fields, rows = read_rows(master_path)
    reasons = [exclusion_reason(row) for row in rows]
    kept = [row for row, reason in zip(rows, reasons) if not reason]
    if len({row['filename'] for row in kept}) != len(kept):
        raise ValueError('duplicate filename values in the selected rows')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(kept)
    print('rows_before', len(rows))
    print('rows_after', len(kept))
    for reason, count in sorted(Counter(reasons).items()):
        print('excluded' if reason else 'kept', reason or 'all_conditions_met', count)
    print('kept_target_class', dict(Counter(row['target_class'] for row in kept)))


if __name__ == '__main__':
    main()
