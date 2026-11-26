import csv
import json
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.preliminary_mlp import CONFIG as ORIGINAL_CONFIG, build_mlp, set_seed, validate
from src.preliminary_data import LABELS, METADATA, save_csv, save_json
from src.run_branch_preliminary import read_table, digest

CONFIG = {**ORIGINAL_CONFIG, 'alphas': [0.1, 0.3, 0.5], 'auxiliary_loss': 'MSE on extent divided by maximum observed damaged train extent',
          'auxiliary_mask': 'true drought or weed and finite observed extent', 'seed': 42}
SOURCE = Path('results/mlp_multimodal_preliminary')
OUTPUT = Path('results/mtl_extent_ablation')


class ExtentMTL(nn.Module):
    def __init__(self, config):
        super().__init__()
        original = build_mlp(2048, config)
        self.shared = nn.Sequential(*list(original.children())[:-1])
        self.damage = original[-1]
        # Preserve the original main initialization random state for controlled comparisons
        with torch.random.fork_rng(devices=[]):
            self.extent = nn.Linear(config['hidden_dimensions'][-1], 1)

    def forward(self, image_features):
        return self.damage(self.shared(image_features))

    def training_outputs(self, image_features):
        shared = self.shared(image_features)
        return self.damage(shared), self.extent(shared).squeeze(1)


def auxiliary_loss(prediction, labels, raw_extent, scale):
    mask = (labels != LABELS['healthy']) & torch.isfinite(raw_extent)
    if mask.any():
        return nn.functional.mse_loss(prediction[mask], raw_extent[mask] / scale), int(mask.sum())
    return prediction.new_zeros(()), 0


def write(path, rows):
    save_csv(path, list(rows[0]), rows)


def make_result(name, alpha, best_epoch, epochs, metrics):
    return dict(model=name, alpha=alpha, seed=42, best_epoch=best_epoch, epochs_completed=epochs,
                accuracy=metrics['accuracy'], macro_f1=metrics['macro_f1'],
                healthy_f1=metrics['per_class']['healthy']['f1'], drought_f1=metrics['per_class']['drought']['f1'],
                weed_f1=metrics['per_class']['weed']['f1'], weed_recall=metrics['per_class']['weed']['recall'],
                weed_to_healthy_errors=metrics['confusion_matrix'][2][0], validation_damage_loss=metrics['loss'])


def save_outputs(name, metrics, probabilities, predicted, targets, rows):
    save_json(OUTPUT / 'metrics' / (name + '.json'), metrics)
    write(OUTPUT / 'confusion_matrices' / (name + '.csv'),
          [dict(true_class=label, **dict(zip(LABELS, counts))) for label, counts in zip(LABELS, metrics['confusion_matrix'])])
    predictions = []
    for i, r in enumerate(rows):
        predictions.append(dict(filename=r['filename'], split='val', farmer_unique_id=r['farmer_unique_id'],
                                true_label=int(targets[i]), predicted_label=int(predicted[i]),
                                **{f'probability_{label}': float(probabilities[i, c]) for label, c in LABELS.items()}))
    write(OUTPUT / 'validation_predictions' / (name + '.csv'), predictions)
    return predictions


def smoke_test(scale):
    set_seed(42)
    old = build_mlp(2048, CONFIG).eval()
    set_seed(42)
    new = ExtentMTL(CONFIG).eval()
    x = torch.randn(4, 2048)
    assert torch.equal(old(x), new(x))
    prediction = torch.tensor([0.2, 0.3, 0.4, 0.5], requires_grad=True)
    labels = torch.tensor([0, 1, 2, 2])
    targets = torch.tensor([float('nan'), scale, scale / 2, float('nan')])
    loss, count = auxiliary_loss(prediction, labels, targets, scale)
    assert count == 2
    loss.backward()
    assert prediction.grad[0] == 0 and prediction.grad[3] == 0
    empty, count = auxiliary_loss(prediction, torch.zeros(4, dtype=torch.long), targets, scale)
    assert count == 0 and empty.item() == 0
    new.train()
    logits, extent = new.training_outputs(x)
    total = nn.functional.cross_entropy(logits, labels) + 0.1 * auxiliary_loss(extent, labels, targets, scale)[0]
    total.backward()
    assert new.extent.weight.grad is not None and new.shared[0].weight.grad is not None
    print('SMOKE passed identical main initialization, masked targets and shared gradient flow', flush=True)


def main():
    for folder in ['checkpoints', 'metrics', 'confusion_matrices', 'validation_predictions', 'training_history']:
        (OUTPUT / folder).mkdir(exist_ok=False)
    torch.set_num_threads(CONFIG['cpu_threads'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    source_paths = [SOURCE / 'best_matched_image_only.pt', SOURCE / 'validation_metrics_matched_image_only.json',
                    SOURCE / 'validation_predictions_matched_image_only.csv', OUTPUT / 'train_extent_metadata.csv']
    hashes = {str(p): digest(p) for p in source_paths}
    original_checkpoint = torch.load(source_paths[0], map_location='cpu', weights_only=True)
    assert original_checkpoint['label_mapping'] == LABELS
    for key in ['learning_rate', 'weight_decay', 'batch_size', 'max_epochs', 'early_stopping_patience', 'dropout', 'hidden_dimensions']:
        assert original_checkpoint['config'][key] == CONFIG[key]
    extent_rows = read_table(OUTPUT / 'train_extent_metadata.csv')
    extent_index = {r['filename']: r for r in extent_rows}
    assert len(extent_index) == len(extent_rows) and all(r['split'] == 'train' for r in extent_rows)
    samples, features, labels = {}, {}, {}
    for split in ['train', 'val']:
        manifest = SOURCE / f'matched_{split}_samples.csv'
        cache = SOURCE / f'image_features_{split}.npz'
        hashes[str(manifest)], hashes[str(cache)] = digest(manifest), digest(cache)
        samples[split] = read_table(manifest)
        assert all(r['split'] == split for r in samples[split])
        assert len(samples[split]) == len({r['filename'] for r in samples[split]})
        with np.load(cache, allow_pickle=False) as saved:
            for field in METADATA:
                assert saved[field].tolist() == [r[field] for r in samples[split]]
            features[split] = torch.from_numpy(saved['features'].copy())
        assert features[split].shape == (len(samples[split]), 2048) and torch.isfinite(features[split]).all()
        labels[split] = torch.tensor([LABELS[r['target_class']] for r in samples[split]], dtype=torch.long)
    assert not {r['farmer_unique_id'] for r in samples['train']} & {r['farmer_unique_id'] for r in samples['val']}
    assert set(extent_index) == {r['filename'] for r in samples['train']}
    extent_values = []
    for r in samples['train']:
        e = extent_index[r['filename']]
        assert all(e[k] == r[k] for k in METADATA + ['site_id'])
        extent_values.append(float(e['extent_raw']) if e['extent_raw'] != '' else float('nan'))
    raw_extent = torch.tensor(extent_values, dtype=torch.float32)
    mask = (labels['train'] != 0) & torch.isfinite(raw_extent)
    scale = float(raw_extent[mask].max())
    assert scale > 0
    smoke_test(scale)
    baseline_metrics = json.loads(source_paths[1].read_text())
    baseline_predictions = read_table(source_paths[2])
    indexed = {r['filename']: r for r in baseline_predictions}
    assert set(indexed) == {r['filename'] for r in samples['val']}
    baseline_predictions = [indexed[r['filename']] for r in samples['val']]
    for r, m in zip(baseline_predictions, samples['val']):
        assert r['split'] == 'val' and int(r['true_label']) == LABELS[m['target_class']] and r['farmer_unique_id'] == m['farmer_unique_id']
    baseline_p = torch.tensor([int(r['predicted_label']) for r in baseline_predictions])
    baseline_probs = torch.tensor([[float(r[f'probability_{c}']) for c in LABELS] for r in baseline_predictions])
    saved_predictions = {'M1_baseline': save_outputs('M1_baseline', baseline_metrics, baseline_probs, baseline_p, labels['val'], samples['val'])}
    results = [make_result('M1_baseline', '', original_checkpoint['best_epoch'], 0, baseline_metrics)]
    record = dict(config=CONFIG, source_hashes=hashes, baseline='unchanged first version matched_image_only',
                  shared_representation='2048 cached frozen ResNet features then shared 512 and 128 unit MLP layers',
                  initialization='Same seed and fresh main MLP initialization as original first version training; no warm start from the fitted baseline head',
                  augmentation='Same cached image features as original M1; no new augmentation or backbone optimization',
                  scheduler='None as in original first version MLP', class_handling='Unweighted damage cross entropy as in original M1',
                  extent_scale=scale, extent_choice='Single linear regression output with masked MSE; targets divided by damaged training maximum for loss scale only; raw values remain unchanged',
                  healthy_auxiliary_count=0, eligible_auxiliary_train_samples=int(mask.sum()), train_samples=len(samples['train']),
                  validation_samples=len(samples['val']), validation_extent_used_for_selection=False,
                  validation_extent_loaded_after_all_training=True, inference_inputs='Image features only', test_data_accessed=False,
                  torch_version=str(torch.__version__), device=str(device), status='training')
    save_json(OUTPUT / 'run_config.json', record)
    print('PREFLIGHT ' + json.dumps({k: record[k] for k in ['train_samples', 'validation_samples', 'extent_scale', 'eligible_auxiliary_train_samples', 'device']}), flush=True)
    for alpha in CONFIG['alphas']:
        name = f'M1_MTL_extent_alpha_{alpha:g}'
        set_seed(42)
        model = ExtentMTL(CONFIG).to(device)
        training = DataLoader(TensorDataset(features['train'], labels['train'], raw_extent), batch_size=CONFIG['batch_size'], shuffle=True,
                              num_workers=0, generator=torch.Generator().manual_seed(42))
        validation = DataLoader(TensorDataset(features['val'], labels['val']), batch_size=CONFIG['batch_size'], shuffle=False,
                                num_workers=0, generator=torch.Generator().manual_seed(42))
        optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
        best, best_epoch, stale, history = -1.0, None, 0, []
        for epoch in range(1, CONFIG['max_epochs'] + 1):
            model.train()
            damage_sum = auxiliary_sum = objective_sum = 0.0
            eligible_count = 0
            for image, target, extent in training:
                image, target, extent = image.to(device), target.to(device), extent.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits, predicted_extent = model.training_outputs(image)
                damage = nn.functional.cross_entropy(logits, target)
                auxiliary, count = auxiliary_loss(predicted_extent, target, extent, scale)
                loss = damage + alpha * auxiliary
                assert torch.isfinite(loss)
                loss.backward()
                optimizer.step()
                damage_sum += damage.item() * len(target)
                auxiliary_sum += auxiliary.item() * count
                eligible_count += count
                objective_sum += loss.item() * len(target)
            metrics, _, _, _ = validate(model, validation, device)
            assert eligible_count == int(mask.sum())
            history.append(dict(epoch=epoch, alpha=alpha, train_damage_loss=damage_sum / len(samples['train']),
                                train_auxiliary_mse=auxiliary_sum / eligible_count, train_total_objective=objective_sum / len(samples['train']),
                                auxiliary_supervised_samples=eligible_count, validation_damage_loss=metrics['loss'],
                                validation_accuracy=metrics['accuracy'], validation_macro_f1=metrics['macro_f1'],
                                validation_weed_recall=metrics['per_class']['weed']['recall'], weed_to_healthy_errors=metrics['confusion_matrix'][2][0]))
            write(OUTPUT / 'training_history' / (name + '.csv'), history)
            if metrics['macro_f1'] > best:
                best, best_epoch, stale = metrics['macro_f1'], epoch, 0
                torch.save(dict(model_state_dict=model.state_dict(), config=CONFIG, alpha=alpha, extent_scale=scale,
                                label_mapping=LABELS, best_epoch=epoch, best_validation_macro_f1=best, source_hashes=hashes),
                           OUTPUT / 'checkpoints' / (name + '.pt'))
            else:
                stale += 1
            print(f'{name} epoch {epoch} val_macro_f1 {metrics["macro_f1"]:.6f} weed_recall {metrics["per_class"]["weed"]["recall"]:.6f} best {best:.6f}', flush=True)
            if stale >= CONFIG['early_stopping_patience']:
                break
        checkpoint = torch.load(OUTPUT / 'checkpoints' / (name + '.pt'), map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        metrics, probabilities, predicted, targets = validate(model, validation, device)
        assert metrics['macro_f1'] == best
        saved_predictions[name] = save_outputs(name, metrics, probabilities, predicted, targets, samples['val'])
        results.append(make_result(name, alpha, best_epoch, len(history), metrics))
        write(OUTPUT / 'per_run_metrics.csv', results)
    validation_extent_path = Path('analysis/m1_validation_metadata_errors/validation_error_metadata.csv')
    hashes[str(validation_extent_path)] = digest(validation_extent_path)
    validation_extent = read_table(validation_extent_path)
    assert all(r['split'] == 'val' for r in validation_extent)
    val_index = {r['filename']: r for r in validation_extent}
    assert len(val_index) == len(validation_extent) and set(val_index) == set(indexed)
    stratified = []
    for name, predictions in saved_predictions.items():
        buckets = {k: [] for k in ['extent_10', 'extent_20', 'extent_ge_30', 'other_observed_extent', 'missing_extent']}
        for r in predictions:
            metadata = val_index[r['filename']]
            assert int(metadata['true_label']) == r['true_label'] and metadata['farmer_unique_id'] == r['farmer_unique_id']
            if r['true_label'] != LABELS['weed']:
                continue
            raw = metadata['extent_raw']
            if raw == '':
                category = 'missing_extent'
            else:
                extent = float(raw)
                category = 'extent_10' if extent == 10 else 'extent_20' if extent == 20 else 'extent_ge_30' if extent >= 30 else 'other_observed_extent'
            buckets[category].append(r)
        assert sum(len(v) for v in buckets.values()) == 764
        for category, subset in buckets.items():
            correct = sum(r['predicted_label'] == 2 for r in subset)
            wh = sum(r['predicted_label'] == 0 for r in subset)
            stratified.append(dict(model=name, extent_group=category, weed_samples=len(subset), correct_weed=correct,
                                   weed_recall=correct / len(subset) if subset else '', weed_to_healthy_errors=wh,
                                   weed_to_healthy_rate=wh / len(subset) if subset else ''))
    write(OUTPUT / 'extent_stratified_metrics.csv', stratified)
    assert all(digest(Path(p)) == sha for p, sha in hashes.items())
    record.update(status='completed', source_hashes=hashes, original_sources_unchanged=True)
    save_json(OUTPUT / 'run_config.json', record)
    print('FINAL_RESULTS ' + json.dumps(results), flush=True)
    print('EXTENT_STRATA ' + json.dumps(stratified), flush=True)


if __name__ == '__main__':
    main()
