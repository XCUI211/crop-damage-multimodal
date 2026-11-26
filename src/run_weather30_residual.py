import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import pearsonr, spearmanr

from src.preliminary_mlp import build_mlp, set_seed
from src.preliminary_data import LABELS, METADATA, save_csv, save_json
from src.run_branch_preliminary import read_table, digest, validate

CONFIG = dict(seeds=[42, 123, 2026], batch_size=128, num_workers=0, cpu_threads=4,
              learning_rate=1e-3, weight_decay=1e-4, max_epochs=30, patience=5, dropout=0.2,
              loss='unweighted CrossEntropyLoss', optimizer='AdamW', summary_std_ddof=1)
FEATURES = ['temp_mean_30d', 'temp_min_30d', 'temp_max_30d', 'temp_std_30d', 'rain_sum_30d', 'dry_days_30d']
MODELS = {'M2_rain30': ([4, 5], 16), 'M2_temp30_rain30': (list(range(6)), 32)}
SUMMARY_METRICS = ['accuracy', 'macro_f1', 'healthy_f1', 'drought_f1', 'weed_f1',
                   'm1_errors_corrected', 'correction_rate', 'm1_correct_predictions_damaged', 'damage_rate']


class ResidualWeather(nn.Module):
    def __init__(self, dimension, hidden):
        super().__init__()
        self.weather = nn.Sequential(nn.Linear(dimension, hidden), nn.ReLU(), nn.LayerNorm(hidden),
                                     nn.Dropout(CONFIG['dropout']), nn.Linear(hidden, 3))
        nn.init.zeros_(self.weather[-1].weight)
        nn.init.zeros_(self.weather[-1].bias)

    def forward(self, image_logits, weather):
        return image_logits + self.weather(weather)


def write(path, rows):
    save_csv(path, list(rows[0]), rows)


def load_weather(path):
    allowed = {'train': {}, 'val': {}}
    payload_hash = hashlib.sha256()
    rejected = 0
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.reader(handle)
        fields = next(reader)
        assert set(FEATURES + ['filename', 'target_class', 'split', 'farmer_unique_id', 'site_id']).issubset(fields)
        split_index = fields.index('split')
        for values in reader:
            split = values[split_index]
            if split not in allowed:
                rejected += 1
                continue
            row = dict(zip(fields, values))
            assert row['filename'] not in allowed[split]
            allowed[split][row['filename']] = row
            payload_hash.update(json.dumps(row, sort_keys=True).encode())
    return allowed, payload_hash.hexdigest(), rejected


def loaders(logits, environment, labels, seed):
    result = {}
    for split in ['train', 'val']:
        dataset = TensorDataset(torch.from_numpy(logits[split]), torch.from_numpy(environment[split]), labels[split])
        result[split] = DataLoader(dataset, batch_size=CONFIG['batch_size'], shuffle=split == 'train', num_workers=0,
                                   generator=torch.Generator().manual_seed(seed))
        if split == 'train':
            result['train_eval'] = DataLoader(dataset, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=0,
                                               generator=torch.Generator().manual_seed(seed))
    return result


def errors(predicted, truth, original):
    wrong = original != truth
    corrected = int(((predicted == truth) & wrong).sum())
    damaged = int(((predicted != truth) & ~wrong).sum())
    return dict(total_m1_errors=int(wrong.sum()), m1_errors_corrected=corrected,
                correction_rate=corrected / int(wrong.sum()), m1_errors_still_wrong=int(wrong.sum()) - corrected,
                different_wrong_class=int((wrong & (predicted != truth) & (predicted != original)).sum()),
                original_m1_correct=int((~wrong).sum()), m1_correct_predictions_damaged=damaged,
                damage_rate=damaged / int((~wrong).sum()), net_correct_change=corrected - damaged)


def result_row(name, seed, best_epoch, epochs, metrics, predicted, truth, original, baseline):
    row = dict(model=name, seed=seed, best_epoch=best_epoch, epochs_completed=epochs,
               accuracy=metrics['accuracy'], macro_f1=metrics['macro_f1'], validation_cross_entropy_loss=metrics['loss'],
               delta_macro_f1=metrics['macro_f1'] - baseline['macro_f1'], delta_accuracy=metrics['accuracy'] - baseline['accuracy'])
    for label in LABELS:
        row.update({f'{label}_{key}': value for key, value in metrics['per_class'][label].items()})
    row.update(errors(predicted, truth, original))
    assert abs(row['delta_accuracy'] - row['net_correct_change'] / len(truth)) < 1e-12
    return row


def save_evaluation(run, metrics, probabilities, targets, predicted, rows, original):
    save_json(run / 'validation_metrics.json', metrics)
    write(run / 'confusion_matrix.csv', [dict(true_class=label, **dict(zip(LABELS, counts)))
                                        for label, counts in zip(LABELS, metrics['confusion_matrix'])])
    predictions = []
    for i, row in enumerate(rows):
        predictions.append(dict(filename=row['filename'], farmer_unique_id=row['farmer_unique_id'], split='val',
                                true_label=int(targets[i]), predicted_label=int(predicted[i]), m1_predicted_label=int(original[i]),
                                **{f'probability_{label}': float(probabilities[i, c]) for label, c in LABELS.items()}))
    write(run / 'validation_predictions.csv', predictions)


def main(args):
    output, source = args.output, args.source
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(CONFIG['cpu_threads'])
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    paths = [source / 'best_matched_image_only.pt', source / 'validation_predictions_matched_image_only.csv',
             source / 'validation_metrics_matched_image_only.json']
    hashes = {str(p): digest(p) for p in paths}
    checkpoint = torch.load(paths[0], map_location='cpu', weights_only=True)
    assert checkpoint['label_mapping'] == LABELS and checkpoint['input_dimension'] == 2048
    assert tuple(checkpoint['input_modalities']) == ('image',)
    image_model = build_mlp(2048, checkpoint['config']).to(device)
    image_model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    image_model.requires_grad_(False).eval()
    old_metrics = json.loads(paths[2].read_text())
    old_predictions = read_table(paths[1])
    assert all(r['split'] == 'val' for r in old_predictions)
    old_index = {r['filename']: r for r in old_predictions}
    assert len(old_index) == len(old_predictions)
    weather, weather_hash, rejected = load_weather(args.weather)
    rows, logits, labels, raw = {}, {}, {}, {}
    for split in ['train', 'val']:
        manifest = source / f'matched_{split}_samples.csv'
        cache_path = source / f'image_features_{split}.npz'
        hashes[str(manifest)], hashes[str(cache_path)] = digest(manifest), digest(cache_path)
        rows[split] = read_table(manifest)
        assert all(r['split'] == split for r in rows[split])
        assert len(rows[split]) == len({r['filename'] for r in rows[split]})
        assert set(weather[split]) == {r['filename'] for r in rows[split]}
        raw_rows, selected_rows = [], []
        for row in rows[split]:
            w = weather[split][row['filename']]
            assert all(w[k] == row[k] for k in METADATA + ['site_id'])
            raw_rows.append([float(w[f]) for f in FEATURES])
            selected_rows.append({k: w[k] for k in METADATA + ['site_id', 'image_date'] + FEATURES})
        raw[split] = np.asarray(raw_rows, dtype=np.float64)
        if not np.isfinite(raw[split]).all():
            bad = np.argwhere(~np.isfinite(raw[split]))
            raise ValueError(f'Missing or invalid weather values in {split}: {bad.tolist()}')
        write(output / f'aligned_weather_{split}.csv', selected_rows)
        labels[split] = torch.tensor([LABELS[r['target_class']] for r in rows[split]], dtype=torch.long)
        with np.load(cache_path, allow_pickle=False) as cache:
            for field in METADATA:
                assert cache[field].tolist() == [r[field] for r in rows[split]]
            features = torch.from_numpy(cache['features'].copy())
        assert features.shape == (len(rows[split]), 2048) and torch.isfinite(features).all()
        with torch.inference_mode():
            logits[split] = torch.cat([image_model(batch.to(device)).cpu() for batch in features.split(checkpoint['config']['batch_size'])]).numpy()
        assert np.isfinite(logits[split]).all()
        np.savez(output / f'frozen_m1_logits_{split}.npz', logits=logits[split],
                 **{field: np.asarray([r[field] for r in rows[split]], dtype=str) for field in METADATA})
    train_farmers = {r['farmer_unique_id'] for r in rows['train']}
    val_farmers = {r['farmer_unique_id'] for r in rows['val']}
    assert not train_farmers & val_farmers
    assert not {r['filename'] for r in rows['train']} & {r['filename'] for r in rows['val']}
    assert set(old_index) == {r['filename'] for r in rows['val']}
    original = torch.from_numpy(logits['val']).argmax(1)
    recovered_probs = torch.from_numpy(logits['val']).softmax(1)
    for i, row in enumerate(rows['val']):
        previous = old_index[row['filename']]
        assert int(previous['true_label']) == labels['val'][i]
        assert previous['farmer_unique_id'] == row['farmer_unique_id']
        assert int(previous['predicted_label']) == original[i]
        np.testing.assert_allclose(recovered_probs[i].numpy(), [float(previous[f'probability_{c}']) for c in LABELS], rtol=1e-6, atol=1e-7)
    mean, std = raw['train'].mean(0), raw['train'].std(0, ddof=0)
    scale = np.where(std == 0, 1, std)
    standardized = {split: ((raw[split] - mean) / scale).astype(np.float32) for split in rows}
    scaler = dict(fit_split='train', fit_samples=len(rows['train']), features=FEATURES, mean=mean.tolist(), std=std.tolist(), scale=scale.tolist(), ddof=0,
                  zero_variance_features=[f for f, s in zip(FEATURES, std) if s == 0])
    save_json(output / 'weather_scaler.json', scaler)
    correlations = dict(fit_split='train', count=len(rows['train']), features=['rain_sum_30d', 'dry_days_30d'],
                        pearson=float(pearsonr(raw['train'][:, 4], raw['train'][:, 5]).statistic),
                        spearman=float(spearmanr(raw['train'][:, 4], raw['train'][:, 5]).statistic))
    save_json(output / 'train_rainfall_correlations.json', correlations)
    base_loaders = loaders(logits, standardized, labels, 42)
    zero_model = ResidualWeather(6, 32).to(device)
    baseline, probs, truth, baseline_pred = validate(zero_model, base_loaders['val'], device)
    assert baseline['confusion_matrix'] == old_metrics['confusion_matrix']
    assert baseline['macro_f1'] == old_metrics['macro_f1'] and baseline['accuracy'] == old_metrics['accuracy']
    assert abs(baseline['loss'] - old_metrics['loss']) < 1e-6
    baseline_dir = output / 'M1'
    baseline_dir.mkdir()
    save_evaluation(baseline_dir, old_metrics, probs, truth, baseline_pred, rows['val'], original)
    baseline_row = result_row('M1', checkpoint['config']['random_seed'], checkpoint['best_epoch'], 0, old_metrics,
                              baseline_pred, truth, original, old_metrics)
    results = [baseline_row]
    all_history = []
    record = dict(config=CONFIG, model_definitions={name: dict(features=[FEATURES[i] for i in indices], hidden=hidden)
                                                  for name, (indices, hidden) in MODELS.items()},
                  source_hashes=hashes, m1_source='first version matched_image_only', weather_source=str(args.weather),
                  weather_train_val_payload_sha256=weather_hash, rejected_split_rows=rejected,
                  split_gate='Only the split selector is inspected before rejecting non train val records; no excluded payload is retained or used',
                  train_samples=len(rows['train']), validation_samples=len(rows['val']), train_farmers=len(train_farmers),
                  validation_farmers=len(val_farmers), farmer_overlap=0, logits_exact_prediction_match=True,
                  recovered_probability_tolerance=dict(rtol=1e-6, atol=1e-7), scaler=scaler, correlations=correlations,
                  baseline_existing_metrics=old_metrics, baseline_recovered_metrics=baseline, device=str(device),
                  torch_version=str(torch.__version__), checkpoint_selection='highest validation Macro F1 including epoch zero; ties keep earlier epoch',
                  test_sample_payload_used=False, test_evaluations=0, image_retrained=False, status='preflight_passed')
    save_json(output / 'run_config.json', record)
    print('PREFLIGHT ' + json.dumps({k: record[k] for k in ['train_samples', 'validation_samples', 'train_farmers', 'validation_farmers', 'farmer_overlap', 'correlations', 'baseline_existing_metrics']}), flush=True)
    for name, (indices, hidden) in MODELS.items():
        environment = {split: standardized[split][:, indices].copy() for split in rows}
        for seed in CONFIG['seeds']:
            set_seed(seed)
            run = output / name / f'seed_{seed}'
            run.mkdir(parents=True)
            model = ResidualWeather(len(indices), hidden).to(device)
            batches = loaders(logits, environment, labels, seed)
            for mode in [True, False]:
                model.train(mode)
                with torch.no_grad():
                    for split in ['train', 'val']:
                        for image, weather_batch, _ in batches[split]:
                            image = image.to(device)
                            assert torch.equal(model(image, weather_batch.to(device)), image)
            best, best_epoch, stale = baseline['macro_f1'], 0, 0
            history = []
            def checkpoint_save(epoch, score):
                torch.save(dict(model_state_dict=model.state_dict(), model=name, seed=seed, best_epoch=epoch,
                                best_validation_macro_f1=score, features=[FEATURES[i] for i in indices], hidden=hidden,
                                config=CONFIG, scaler=scaler, label_mapping=LABELS, m1_checkpoint_sha256=hashes[str(paths[0])]), run / 'best_model.pt')
            checkpoint_save(0, best)
            optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
            for epoch in range(CONFIG['max_epochs'] + 1):
                optimization_loss = ''
                if epoch:
                    model.train()
                    total = 0.0
                    for image, weather_batch, target in batches['train']:
                        optimizer.zero_grad(set_to_none=True)
                        z = model(image.to(device), weather_batch.to(device))
                        loss = nn.functional.cross_entropy(z, target.to(device))
                        assert torch.isfinite(loss)
                        loss.backward()
                        optimizer.step()
                        total += loss.item() * len(target)
                    optimization_loss = total / len(rows['train'])
                training, _, _, _ = validate(model, batches['train_eval'], device)
                validation, _, _, _ = validate(model, batches['val'], device)
                if epoch == 0:
                    assert validation['confusion_matrix'] == baseline['confusion_matrix']
                    assert validation['macro_f1'] == baseline['macro_f1']
                entry = dict(model=name, seed=seed, epoch=epoch, train_loss=training['loss'], train_macro_f1=training['macro_f1'],
                             validation_loss=validation['loss'], validation_accuracy=validation['accuracy'],
                             validation_macro_f1=validation['macro_f1'], optimization_loss=optimization_loss)
                history.append(entry)
                all_history.append(entry)
                write(run / 'training_history.csv', history)
                if epoch and validation['macro_f1'] > best:
                    best, best_epoch, stale = validation['macro_f1'], epoch, 0
                    checkpoint_save(epoch, best)
                elif epoch:
                    stale += 1
                print(f'{name} seed {seed} epoch {epoch} val_macro_f1 {validation["macro_f1"]:.6f} best {best:.6f}', flush=True)
                if stale >= CONFIG['patience']:
                    break
            saved = torch.load(run / 'best_model.pt', map_location=device, weights_only=True)
            model.load_state_dict(saved['model_state_dict'])
            metrics, probabilities, targets, predicted = validate(model, batches['val'], device)
            assert metrics['macro_f1'] == best
            save_evaluation(run, metrics, probabilities, targets, predicted, rows['val'], original)
            result = result_row(name, seed, best_epoch, len(history) - 1, metrics, predicted, targets, original, old_metrics)
            save_json(run / 'run_result.json', result)
            results.append(result)
            write(output / 'per_seed_results.csv', results)
            write(output / 'epoch_metrics.csv', all_history)
    summary = []
    for name in ['M1'] + list(MODELS):
        selected = [r for r in results if r['model'] == name]
        row = dict(model=name, runs=len(selected), std_interpretation='fixed unchanged baseline' if name == 'M1' else 'sample standard deviation across three seeds')
        for metric in SUMMARY_METRICS:
            values = np.array([r[metric] for r in selected], dtype=float)
            row[metric + '_mean'] = float(values.mean())
            row[metric + '_std'] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary.append(row)
    write(output / 'summary_mean_std.csv', summary)
    assert all(digest(Path(p)) == sha for p, sha in hashes.items())
    assert load_weather(args.weather)[1] == weather_hash
    record.update(status='completed', residual_runs=6, sources_unchanged=True)
    save_json(output / 'run_config.json', record)
    lines = ['# Thirty day weather residual fusion', '',
             'M1 is the unchanged first version matched_image_only checkpoint. Only train and validation sample payloads are used. All six epoch zero predictions exactly match M1. Its displayed standard deviation is zero because the baseline is fixed, not because it was retrained across seeds.', '',
             '| Model | Accuracy | Macro-F1 | Healthy F1 | Drought F1 | Weed F1 | Errors corrected | Correction rate | Correct predictions damaged | Damage rate |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append('| ' + ' | '.join([r['model']] + [f'{r[m + "_mean"]:.6f} +/- {r[m + "_std"]:.6f}' for m in SUMMARY_METRICS]) + ' |')
    rain, both = summary[1], summary[2]
    lines += ['', '## Does rainfall improve over M1?', '',
              f'Mean validation Macro-F1 change: {rain["macro_f1_mean"] - baseline["macro_f1"]:+.6f}. Mean accuracy change: {rain["accuracy_mean"] - baseline["accuracy"]:+.6f}.', '',
              '## Does temperature improve beyond rainfall?', '',
              f'Temperature plus rainfall minus rainfall only: Macro-F1 {both["macro_f1_mean"] - rain["macro_f1_mean"]:+.6f}; accuracy {both["accuracy_mean"] - rain["accuracy_mean"]:+.6f}.', '',
              '## Which classes benefit or worsen?', '']
    for r in summary[1:]:
        lines.append(r['model'] + ': ' + ', '.join(f'{c} F1 change {r[c + "_f1_mean"] - baseline["per_class"][c]["f1"]:+.6f}' for c in LABELS) + '.')
    lines += ['', '## Are corrections offset by damage?', '']
    for r in summary[1:]:
        lines.append(f'{r["model"]}: mean corrected {r["m1_errors_corrected_mean"]:.2f}; mean damaged {r["m1_correct_predictions_damaged_mean"]:.2f}; net {r["m1_errors_corrected_mean"] - r["m1_correct_predictions_damaged_mean"]:+.2f} correct predictions. Correction rate uses M1 wrong samples; damage rate uses M1 correct samples.')
    lines += ['', '## Is the result stable across seeds?', '', '| Model | Seed | Best epoch | Macro-F1 | Accuracy | Corrected | Damaged |', '|---|---:|---:|---:|---:|---:|---:|']
    for r in results[1:]:
        lines.append('| ' + ' | '.join(str(r[k]) for k in ['model', 'seed', 'best_epoch', 'macro_f1', 'accuracy', 'm1_errors_corrected', 'm1_correct_predictions_damaged']) + ' |')
    lines += ['', 'Seed variation is reported above. All runs share the same validation set and use validation for checkpoint selection, including the unchanged baseline at epoch zero. These are exploratory validation results, not causal effects or independent confirmatory estimates.', '']
    (output / 'final_summary.md').write_text('\n'.join(lines), encoding='utf-8')
    print('FINAL_SUMMARY ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train weather residuals against frozen first version M1 using validation only for selection')
    parser.add_argument('--source', type=Path, default=Path('results/mlp_multimodal_preliminary'))
    parser.add_argument('--weather', type=Path, default=Path('analysis/environmental_statistics/long_window_engineered_for_statistics.csv'))
    parser.add_argument('--output', type=Path, default=Path('results/weather30_residual_ablation'))
    main(parser.parse_args())
