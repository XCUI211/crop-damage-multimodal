import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

LABELS = ['healthy', 'drought', 'weed']
SOURCE = Path('results/mlp_multimodal_preliminary')
OUTPUT = Path('analysis/image_error_environment_diagnostic')
MODELS = {'M1': 'matched_image_only', 'M2': 'image_weather', 'M3': 'image_weather_sar'}


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write(name, rows):
    with (OUTPUT / name).open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    paths = {model: SOURCE / f'validation_predictions_{name}.csv' for model, name in MODELS.items()}
    paths['metadata'] = SOURCE / 'matched_val_samples.csv'
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()}
    data = {key: read(path) for key, path in paths.items()}
    indexed = {}
    for key, rows in data.items():
        assert all(r['split'] == 'val' for r in rows)
        indexed[key] = {r['filename']: r for r in rows}
        assert len(indexed[key]) == len(rows)
    names = set(indexed['M1'])
    assert all(set(rows) == names for rows in indexed.values())
    for name in names:
        reference = indexed['metadata'][name]
        for model in MODELS:
            r = indexed[model][name]
            assert int(r['true_label']) == LABELS.index(reference['target_class'])
            assert r['farmer_unique_id'] == reference['farmer_unique_id']
            assert int(r['predicted_label']) in range(3)
    hard = [r['filename'] for r in data['M1'] if r['predicted_label'] != r['true_label']]
    assert hard
    detail = []
    for name in hard:
        original = indexed['M1'][name]
        truth, prediction = int(original['true_label']), int(original['predicted_label'])
        row = dict(indexed['metadata'][name])
        row.pop('image_relpath', None)
        row.update(true_label=truth, m1_predicted_label=prediction)
        for model in ['M2', 'M3']:
            pred = int(indexed[model][name]['predicted_label'])
            status = 'corrected' if pred == truth else ('same_wrong_class' if pred == prediction else 'different_wrong_class')
            row[model.lower() + '_predicted_label'] = pred
            row[model.lower() + '_outcome'] = status
        detail.append(row)
    write('hard_subset_predictions.csv', detail)
    counts = []
    for label in LABELS:
        selected = [r for r in detail if r['target_class'] == label]
        counts.append(dict(target_class=label, hard_sample_count=len(selected), unique_farmers=len({r['farmer_unique_id'] for r in selected})))
    write('hard_subset_class_counts.csv', counts)
    summaries, transitions, per_class = [], [], []
    for model in ['M2', 'M3']:
        matrix = [[0] * 3 for _ in range(3)]
        outcomes = Counter()
        changes = Counter()
        for r in detail:
            truth, pred, old = r['true_label'], r[model.lower() + '_predicted_label'], r['m1_predicted_label']
            matrix[truth][pred] += 1
            outcomes[r[model.lower() + '_outcome']] += 1
            changes[(truth, old, pred)] += 1
        f1s = []
        for c, label in enumerate(LABELS):
            tp = matrix[c][c]
            support = sum(matrix[c])
            predicted = sum(row[c] for row in matrix)
            precision = tp / predicted if predicted else 0.0
            recall = tp / support if support else 0.0
            f1 = 2 * tp / (support + predicted) if support + predicted else 0.0
            f1s.append(f1)
            per_class.append(dict(model=model, target_class=label, precision=precision, recall=recall, f1=f1, support=support))
        corrected = outcomes['corrected']
        assert sum(outcomes.values()) == len(hard)
        summaries.append(dict(model=model, hard_subset_samples=len(hard), accuracy_on_hard_subset=corrected / len(hard),
                              macro_f1_on_hard_subset=sum(f1s) / 3, healthy_f1=f1s[0], drought_f1=f1s[1], weed_f1=f1s[2],
                              m1_errors_corrected=corrected, correction_rate=corrected / len(hard),
                              m1_errors_still_wrong=len(hard) - corrected, same_wrong_class=outcomes['same_wrong_class'],
                              different_wrong_class=outcomes['different_wrong_class']))
        write(model + '_hard_confusion_matrix.csv', [dict(true_class=label, **dict(zip(LABELS, row))) for label, row in zip(LABELS, matrix)])
        for (truth, old, pred), n in sorted(changes.items()):
            transitions.append(dict(model=model, true_class=LABELS[truth], m1_predicted_class=LABELS[old],
                                    model_predicted_class=LABELS[pred], sample_count=n))
    write('hard_subset_summary.csv', summaries)
    write('hard_subset_class_metrics.csv', per_class)
    write('hard_subset_prediction_transitions.csv', transitions)
    overlap = Counter(('both_correct' if r['m2_outcome'] == r['m3_outcome'] == 'corrected' else
                       'M2_only_correct' if r['m2_outcome'] == 'corrected' else
                       'M3_only_correct' if r['m3_outcome'] == 'corrected' else 'neither_correct') for r in detail)
    write('correction_overlap.csv', [dict(outcome=k, sample_count=overlap[k]) for k in ['both_correct', 'M2_only_correct', 'M3_only_correct', 'neither_correct']])
    report = dict(source_files=hashes, models=MODELS, label_mapping=dict(zip(LABELS, range(3))),
                  validation_samples_checked=len(names), hard_subset_samples=len(hard),
                  hard_subset_farmers=len({r['farmer_unique_id'] for r in detail}), class_counts=counts,
                  results=summaries, correction_overlap=dict(overlap), model_training=False,
                  test_data_accessed=False, checkpoint_inference_required=False)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == sha for p, sha in hashes.items())
    report['source_files_unchanged'] = True
    with (OUTPUT / 'diagnostic_metadata.json').open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    lines = ['# Image error environmental diagnostic', '',
             'Only first version saved validation predictions from results/mlp_multimodal_preliminary are used. M1 is matched_image_only, M2 is image_weather and M3 is image_weather_sar. No model training, checkpoint inference or test access was performed.', '',
             f'The fixed hard subset contains {len(hard)} images from {report["hard_subset_farmers"]} farmers. Every image is misclassified by M1. All model filenames, labels, farmers and validation split identifiers were checked before matching. No samples were silently dropped.', '',
             '| True class | Images | Unique farmers |', '|---|---:|---:|']
    for r in counts:
        lines.append(f'| {r["target_class"]} | {r["hard_sample_count"]} | {r["unique_farmers"]} |')
    lines += ['', 'Farmers can appear in several classes; class farmer counts are not additive.', '',
              '| Model | Accuracy | Macro-F1 | Healthy F1 | Drought F1 | Weed F1 | Corrected | Still wrong | Same wrong class | Different wrong class |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        values = [r['model']] + [f'{r[k]:.6f}' for k in ['accuracy_on_hard_subset', 'macro_f1_on_hard_subset', 'healthy_f1', 'drought_f1', 'weed_f1']]
        values += [str(r[k]) for k in ['m1_errors_corrected', 'm1_errors_still_wrong', 'same_wrong_class', 'different_wrong_class']]
        lines.append('| ' + ' | '.join(values) + ' |')
    lines += ['', 'Accuracy equals the correction rate because every selected image was originally wrong. Macro-F1 includes all three classes with zero division mapped to zero. M1 has zero accuracy and zero class F1 on this subset by construction.', '']
    for model in ['M2', 'M3']:
        lines += [f'## {model} confusion matrix', '', 'Rows are true labels and columns are predictions.', '', '| True / predicted | Healthy | Drought | Weed |', '|---|---:|---:|---:|']
        for r in read(OUTPUT / (model + '_hard_confusion_matrix.csv')):
            lines.append('| ' + ' | '.join(r.values()) + ' |')
        lines.append('')
    lines += ['## Interpretation', '',
              f'Both models correct {overlap["both_correct"]} images; only M2 corrects {overlap["M2_only_correct"]}; only M3 corrects {overlap["M3_only_correct"]}; neither corrects {overlap["neither_correct"]}.', '',
              'Corrections demonstrate complementary predictions from the saved multimodal models on image model errors. They do not isolate the contribution of weather or SAR: the fitted classifier parameters also differ. This conditional diagnostic cannot establish overall benefit because it deliberately excludes images M1 gets right. It also does not measure environmental information independently of image features. No all validation performance comparison or causal claim is made.', '',
              'Different wrong class counts include only predictions that remain wrong and differ from the original M1 prediction. Detailed true class and prediction transitions are saved separately.', '',
              'All metrics are descriptive on an existing validation selected subset. Shared farmers and repeated observations mean images are not independent replicates. Source hashes are stored in diagnostic_metadata.json.', '']
    with (OUTPUT / 'diagnostic_summary.md').open('x', encoding='utf-8') as handle:
        handle.write('\n'.join(lines))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
