import argparse
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
import torchvision
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet50_Weights

from src.dataset import LABELS
from src.evaluate import metrics_from_confusion, write_json
from src.joint_multimodal_model import JointMultimodalModel
from src.preliminary_data import SAR_FEATURES, WEATHER_FEATURES, apply_scaler, fit_scaler, prepare, save_csv, save_json


CONFIG = {
    'seed': 42,
    'batch_size': 64,
    'num_workers': 0,
    'cpu_threads': 4,
    'warmup_epochs': 4,
    'joint_max_epochs': 20,
    'early_stopping_patience': 5,
    'new_layers_lr': 1e-4,
    'layer4_lr': 1e-5,
    'weight_decay': 1e-4,
    'class_weight_ratio_threshold': 2.0,
    'dropout': 0.3,
    'mixed_precision': True,
    'crop_scale': [0.8, 1.0],
    'horizontal_flip': 0.5,
    'rotation_degrees': 5,
    'test_rows_materialized': False,
    'test_evaluations': 0,
}


class JointDataset(Dataset):
    def __init__(self, rows, root, weights, weather, sar, training, config):
        self.rows = rows
        self.root = root
        self.weather = weather
        self.sar = sar
        evaluation = weights.transforms()
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=tuple(config['crop_scale'])),
            transforms.RandomHorizontalFlip(p=config['horizontal_flip']),
            transforms.RandomRotation(config['rotation_degrees']),
            transforms.ToTensor(),
            transforms.Normalize(mean=evaluation.mean, std=evaluation.std),
        ]) if training else evaluation

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row['image_relpath']) as source:
            image = self.transform(source.convert('RGB'))
        filename = row['filename']
        return (
            image,
            torch.from_numpy(self.weather[filename]),
            torch.from_numpy(self.sar[filename]),
            LABELS[row['target_class']],
            filename,
        )


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def selected_rows(path):
    rows = []
    with path.open('r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.reader(handle)
        fields = next(reader)
        split_index = fields.index('split')
        for cells in reader:
            if len(cells) != len(fields):
                raise ValueError(f'Malformed CSV row in {path}')
            if cells[split_index] == 'test':
                continue
            if cells[split_index] not in {'train', 'val'}:
                raise ValueError(f'Unexpected split value in {path}')
            rows.append(dict(zip(fields, cells)))
    return fields, rows


def class_loss(train_rows, device):
    counts = [sum(row['target_class'] == label for row in train_rows) for label in LABELS]
    if min(counts) == 0:
        raise ValueError('Training split is missing a target class')
    ratio = max(counts) / min(counts)
    weights = np.asarray([sum(counts) / (len(counts) * count) for count in counts], dtype=np.float32)
    active_weights = torch.tensor(weights, dtype=torch.float32, device=device) if ratio >= CONFIG['class_weight_ratio_threshold'] else None
    criterion = nn.CrossEntropyLoss(weight=active_weights, reduction='sum')
    description = {
        'name': 'weighted CrossEntropyLoss' if active_weights is not None else 'CrossEntropyLoss',
        'train_class_counts': dict(zip(LABELS, counts)),
        'max_to_min_ratio': ratio,
        'weights': dict(zip(LABELS, weights.tolist())) if active_weights is not None else None,
        'rule': 'Match the image-only training rule: inverse frequency weights when class count ratio is at least the configured threshold',
    }
    return criterion, description


def build_loaders(rows, root, weights, features, config):
    loaders = {}
    for split in ('train', 'val'):
        chosen = [row for row in rows if row['split'] == split]
        dataset = JointDataset(chosen, root, weights, features['weather'][split], features['sar'][split], split == 'train', config)
        generator = torch.Generator().manual_seed(config['seed'])
        loaders[split] = DataLoader(
            dataset, batch_size=config['batch_size'], shuffle=split == 'train',
            num_workers=config['num_workers'], pin_memory=torch.cuda.is_available(),
            drop_last=False, generator=generator,
        )
    return loaders


def make_optimizer(model, stage, config):
    optimizer = torch.optim.AdamW(
        [{'params': model.new_parameters(), 'lr': config['new_layers_lr']}],
        weight_decay=config['weight_decay'],
    )
    if stage == 'joint':
        optimizer.add_param_group({'params': model.layer4_parameters(), 'lr': config['layer4_lr']})
    return optimizer


def batch_forward(model, images, weather, sar, multimodal):
    return model(images, weather, sar) if multimodal else model(images)


def train_epoch(model, loader, criterion, optimizer, scaler, device, amp, stage, multimodal):
    model.configure_stage(stage)
    loss_numerator = 0.0
    loss_denominator = 0.0
    started = time.monotonic()
    for step, (images, weather, sar, labels, _) in enumerate(loader, 1):
        images = images.to(device, non_blocking=True)
        weather = weather.to(device, non_blocking=True)
        sar = sar.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = batch_forward(model, images, weather, sar, multimodal)
            loss_sum = criterion(logits, labels)
            normalizer = criterion.weight[labels].sum() if criterion.weight is not None else len(labels)
            loss = loss_sum / normalizer
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite training loss at {stage} batch {step}')
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_numerator += loss_sum.detach().item()
        loss_denominator += normalizer.detach().item() if torch.is_tensor(normalizer) else normalizer
        if step == 1 or step % 50 == 0 or step == len(loader):
            print(json.dumps({
                'model': 'M3_joint' if multimodal else 'M1_joint', 'stage': stage,
                'batch': step, 'batches': len(loader), 'loss': loss_numerator / loss_denominator,
                'elapsed_seconds': round(time.monotonic() - started, 1),
            }), flush=True)
    return loss_numerator / loss_denominator


@torch.inference_mode()
def evaluate(model, loader, criterion, device, amp, multimodal):
    model.eval()
    confusion = torch.zeros((3, 3), dtype=torch.int64)
    loss_numerator = 0.0
    loss_denominator = 0.0
    prediction_rows = []
    class_names = list(LABELS)
    for images, weather, sar, labels, filenames in loader:
        images = images.to(device, non_blocking=True)
        weather = weather.to(device, non_blocking=True)
        sar = sar.to(device, non_blocking=True)
        labels_device = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = batch_forward(model, images, weather, sar, multimodal)
            loss_sum = criterion(logits, labels_device)
        normalizer = criterion.weight[labels_device].sum() if criterion.weight is not None else len(labels)
        loss_numerator += loss_sum.item()
        loss_denominator += normalizer.item() if torch.is_tensor(normalizer) else normalizer
        probabilities = logits.softmax(dim=1).float().cpu()
        predicted = logits.argmax(dim=1).cpu()
        truth = labels.long()
        confusion += torch.bincount(truth * 3 + predicted, minlength=9).reshape(3, 3)
        for filename, y, yhat, probs in zip(filenames, truth.tolist(), predicted.tolist(), probabilities.tolist()):
            prediction_rows.append({
                'filename': filename, 'split': 'val', 'true_label': y,
                'predicted_label': yhat, 'true_class': class_names[y],
                'predicted_class': class_names[yhat],
                **{f'probability_{name}': probs[index] for name, index in LABELS.items()},
            })
    metrics = metrics_from_confusion(confusion)
    metrics['loss'] = loss_numerator / loss_denominator
    return metrics, prediction_rows


def save_predictions(path, rows):
    if not rows:
        raise ValueError('Cannot save empty validation predictions')
    save_csv(path, list(rows[0]), rows)


def run_one(model_name, multimodal, rows, features, weights, root, output, device, criterion, config, data_hashes):
    run_dir = output / model_name
    run_dir.mkdir(parents=True, exist_ok=False)
    seed_everything(config['seed'])
    model = JointMultimodalModel(multimodal, multimodal, weights=weights, dropout=config['dropout']).to(device)
    seed_everything(config['seed'])
    loaders = build_loaders(rows, root, weights, features, config)
    scaler = torch.amp.GradScaler(device.type, enabled=config['mixed_precision'] and device.type == 'cuda')
    amp = config['mixed_precision'] and device.type == 'cuda'
    best_macro_f1 = -1.0
    best_epoch = None
    stale_joint_epochs = 0
    history = []
    epoch_number = 0
    started = time.monotonic()

    optimizer = make_optimizer(model, 'warmup', config)
    for stage, epochs in (('warmup', config['warmup_epochs']), ('joint', config['joint_max_epochs'])):
        model.configure_stage(stage)
        if stage == 'joint':
            optimizer.add_param_group({'params': model.layer4_parameters(), 'lr': config['layer4_lr']})
        for stage_epoch in range(1, epochs + 1):
            epoch_number += 1
            train_loss = train_epoch(model, loaders['train'], criterion, optimizer, scaler, device, amp, stage, multimodal)
            metrics, predictions = evaluate(model, loaders['val'], criterion, device, amp, multimodal)
            entry = {
                'epoch': epoch_number, 'stage': stage, 'stage_epoch': stage_epoch,
                'train_loss': train_loss, 'validation_loss': metrics['loss'],
                'validation_accuracy': metrics['accuracy'], 'validation_macro_f1': metrics['macro_f1'],
            }
            for label, class_metrics in metrics['per_class'].items():
                for metric, value in class_metrics.items():
                    entry[f'validation_{label}_{metric}'] = value
            history.append(entry)
            save_csv(run_dir / 'training_history.csv', list(entry), history)
            if metrics['macro_f1'] > best_macro_f1:
                best_macro_f1 = metrics['macro_f1']
                best_epoch = epoch_number
                torch.save({
                    'model_state_dict': model.state_dict(), 'model': model_name,
                    'seed': config['seed'], 'epoch': epoch_number, 'stage': stage,
                    'best_validation_macro_f1': best_macro_f1, 'config': config,
                    'label_mapping': LABELS, 'input_hashes': data_hashes,
                    'weather_scaler': features['weather_scaler'], 'sar_scaler': features['sar_scaler'],
                    'optimizer_state_dict': optimizer.state_dict(),
                }, run_dir / 'best_model.pt')
                write_json(run_dir / 'best_validation_metrics.json', metrics)
                save_predictions(run_dir / 'best_validation_predictions.csv', predictions)
                with (run_dir / 'best_validation_confusion_matrix.csv').open('w', encoding='utf-8', newline='') as handle:
                    writer = csv.writer(handle)
                    writer.writerow(['true_class_predicted_columns'] + list(LABELS))
                    for label, values in zip(LABELS, metrics['confusion_matrix']):
                        writer.writerow([label] + values)
                stale_joint_epochs = 0
            elif stage == 'joint':
                stale_joint_epochs += 1
            print('EPOCH_COMPLETE ' + json.dumps({'model': model_name, **entry, 'best_validation_macro_f1': best_macro_f1, 'stale_joint_epochs': stale_joint_epochs}), flush=True)
            if stage == 'joint' and stale_joint_epochs >= config['early_stopping_patience']:
                print(f'EARLY_STOPPING {model_name} at epoch {epoch_number}', flush=True)
                break
        if stage == 'joint' and stale_joint_epochs >= config['early_stopping_patience']:
            break

    checkpoint = torch.load(run_dir / 'best_model.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    selected_metrics, selected_predictions = evaluate(model, loaders['val'], criterion, device, amp, multimodal)
    if abs(selected_metrics['macro_f1'] - best_macro_f1) > 1e-12:
        raise RuntimeError('Restored checkpoint score differs from the selected validation score')
    result = {
        'model': model_name, 'seed': config['seed'], 'best_epoch': best_epoch,
        'epochs_completed': epoch_number, 'train_samples': len(loaders['train'].dataset),
        'validation_samples': len(loaders['val'].dataset), 'validation_macro_f1': selected_metrics['macro_f1'],
        'validation_loss': selected_metrics['loss'], 'validation_accuracy': selected_metrics['accuracy'],
        'per_class_validation_f1': {name: value['f1'] for name, value in selected_metrics['per_class'].items()},
        'elapsed_seconds': time.monotonic() - started,
        'test_evaluations': 0, 'test_data_materialized': False,
    }
    write_json(run_dir / 'run_result.json', result)
    return result


def main(args):
    root = args.root.resolve()
    output = (root / args.output).resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing experiment directory: {output}')
    output.mkdir(parents=True, exist_ok=False)
    config = dict(CONFIG)
    torch.set_num_threads(config['cpu_threads'])
    seed_everything(config['seed'])
    write_json(output / 'run_config.json', {
        'status': 'running', 'experiment': 'joint multimodal fine tuning seed 42',
        'config': config, 'seed_scope': '42 only', 'test_data_materialized': False,
        'requested_models': ['M1_joint', 'M3_joint'],
    })

    matched, raw_weather, raw_sar, data_quality = prepare(root, output)
    train_rows = [row for row in matched if row['split'] == 'train']
    val_rows = [row for row in matched if row['split'] == 'val']
    if len(train_rows) + len(val_rows) != len(matched) or not train_rows or not val_rows:
        raise ValueError('Matched experiment cohort must contain train and validation only')
    if {row['split'] for row in matched} - {'train', 'val'}:
        raise ValueError('Unexpected split entered the matched cohort')

    train_weather = np.asarray([raw_weather[row['filename']] for row in train_rows], dtype=np.float64)
    train_sar = np.asarray([raw_sar[row['filename']] for row in train_rows], dtype=np.float64)
    weather_scaler = fit_scaler(train_weather, train_rows, WEATHER_FEATURES)
    sar_scaler = fit_scaler(train_sar, train_rows, SAR_FEATURES)
    features = {'weather_scaler': weather_scaler, 'sar_scaler': sar_scaler, 'weather': {}, 'sar': {}}
    for split, split_rows in (('train', train_rows), ('val', val_rows)):
        features['weather'][split] = {
            row['filename']: apply_scaler(np.asarray([raw_weather[row['filename']]], dtype=np.float64), weather_scaler)[0]
            for row in split_rows
        }
        features['sar'][split] = {
            row['filename']: apply_scaler(np.asarray([raw_sar[row['filename']]], dtype=np.float64), sar_scaler)[0]
            for row in split_rows
        }
    write_json(output / 'weather_scaler.json', weather_scaler)
    write_json(output / 'sar_scaler.json', sar_scaler)
    write_json(output / 'data_quality_report.json', data_quality)

    weights = ResNet50_Weights.DEFAULT
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = config['mixed_precision'] and device.type == 'cuda'
    criterion, loss_description = class_loss(train_rows, device)
    manifest_paths = [
        output / 'matched_train_samples.csv', output / 'matched_val_samples.csv',
        output / 'weather_pivot_train.csv', output / 'weather_pivot_val.csv',
        output / 'sar_prepared_train.csv', output / 'sar_prepared_val.csv',
        output / 'weather_scaler.json', output / 'sar_scaler.json',
    ]
    data_hashes = {path.name: sha256_file(path) for path in manifest_paths}
    records = []
    for model_name, multimodal in (('M1_joint', False), ('M3_joint', True)):
        records.append(run_one(
            model_name, multimodal, matched, features, weights, root, output,
            device, criterion, config, data_hashes,
        ))
        save_csv(output / 'comparison_results.csv', list(records[0]), records)
    comparison = {
        'seed': config['seed'],
        'train': len(train_rows), 'validation': len(val_rows),
        'test_evaluations': 0, 'test_data_materialized': False,
        'm1_validation_macro_f1': records[0]['validation_macro_f1'],
        'm3_validation_macro_f1': records[1]['validation_macro_f1'],
        'm3_minus_m1_validation_macro_f1': records[1]['validation_macro_f1'] - records[0]['validation_macro_f1'],
    }
    summary = {
        'status': 'completed', 'experiment': 'joint multimodal fine tuning seed 42',
        'config': config, 'device': str(device),
        'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
        'torch_version': str(torch.__version__), 'torchvision_version': str(torchvision.__version__),
        'pretrained_weights': weights.url, 'mixed_precision_active': amp,
        'input_hashes_train_validation_only': data_hashes,
        'loss': loss_description, 'checkpoint_selection': 'highest validation Macro-F1',
        'matched_cohort': {'train': len(train_rows), 'validation': len(val_rows), 'test': 0},
        'results': records, 'comparison': comparison,
        'test_set_used': False,
        'notes': [
            'M1 and M3 use the exact same matched train and validation rows.',
            'Weather and SAR scalers are fitted only on train rows.',
            'All complete-case exclusions and diagnostics are in data_quality_report.json.',
            'ResNet stage one is fully frozen; stage two trains only layer4 plus new heads.',
        ],
    }
    write_json(output / 'experiment_summary.json', summary)
    lines = [
        '# Joint multimodal fine tuning experiment', '',
        'Seed: 42. The test split was not materialized, loaded, or evaluated.', '',
        '| Model | Best epoch | Validation loss | Validation Macro-F1 |',
        '|---|---:|---:|---:|',
    ]
    for result in records:
        lines.append(f"| {result['model']} | {result['best_epoch']} | {result['validation_loss']:.6f} | {result['validation_macro_f1']:.6f} |")
    lines.extend([
        '', f"M3 minus M1 validation Macro-F1: {comparison['m3_minus_m1_validation_macro_f1']:+.6f}.",
        '', 'M1 and M3 share the same train/validation image cohort, image transforms, epoch schedule, optimizer family, checkpoint criterion, and seed. M3 adds 20 standardized daily weather values and three standardized SAR features; scalers are fitted on training samples only.',
        '', 'Full per-epoch train/validation losses and validation Macro-F1 are recorded in each model directory. Validation predictions and the best validation checkpoint are saved separately for each model.',
    ])
    (output / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('EXPERIMENT_COMPLETE ' + json.dumps(comparison), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run an isolated seed 42 ResNet-50 joint multimodal fine-tuning comparison')
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--output', type=Path, default=Path('results/joint_multimodal_finetuning'))
    main(parser.parse_args())
