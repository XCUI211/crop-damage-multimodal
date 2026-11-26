import json
import os
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.transforms import functional as TF
from PIL import Image

from src.dataset import CropDataset
from src.preliminary_mlp import CONFIG, set_seed, train_model
from src.preliminary_data import LABELS, METADATA, save_csv, save_json
from src.run_branch_preliminary import read_table, digest

SOURCE = Path('results/mlp_multimodal_preliminary')
OUTPUT = Path('results/image_resolution_ablation')
EXTRACTION_BATCH = 16


class FullImage:
    def __init__(self, size, mean, std):
        self.size, self.mean, self.std = size, mean, std

    def __call__(self, image):
        width, height = image.size
        factor = self.size / max(width, height)
        resized_width = max(1, min(self.size, round(width * factor)))
        resized_height = max(1, min(self.size, round(height * factor)))
        resized = image.resize((resized_width, resized_height), resample=Image.Resampling.BILINEAR)
        tensor = TF.normalize(TF.to_tensor(resized), self.mean, self.std)
        left = (self.size - resized_width) // 2
        top = (self.size - resized_height) // 2
        return torch.nn.functional.pad(tensor, (left, self.size - resized_width - left,
                                               top, self.size - resized_height - top), value=0.0)


def write(path, rows):
    save_csv(path, list(rows[0]), rows)


def smoke_transform(transform):
    for width, height in [(400, 200), (200, 400), (333, 217), (217, 333), (224, 224)]:
        image = Image.new('RGB', (width, height), color=(240, 120, 30))
        tensor = transform(image)
        assert tensor.shape == (3, transform.size, transform.size) and torch.isfinite(tensor).all()
        active = tensor.abs().sum(0) > 0
        points = active.nonzero()
        h = int(points[:, 0].max() - points[:, 0].min() + 1)
        w = int(points[:, 1].max() - points[:, 1].min() + 1)
        assert max(w, h) == transform.size
        assert abs(w - width * transform.size / max(width, height)) <= 0.5
        assert abs(h - height * transform.size / max(width, height)) <= 0.5
        assert int(active.sum()) == w * h
        assert torch.equal(tensor, transform(image))


def collect_metrics(name, run):
    metrics = json.loads((run / 'validation_metrics_matched_image_only.json').read_text())
    return dict(setup=name, seed=42, accuracy=metrics['accuracy'], macro_f1=metrics['macro_f1'],
                healthy_f1=metrics['per_class']['healthy']['f1'], drought_f1=metrics['per_class']['drought']['f1'],
                weed_f1=metrics['per_class']['weed']['f1'], weed_recall=metrics['per_class']['weed']['recall'],
                weed_to_healthy_errors=metrics['confusion_matrix'][2][0], healthy_to_weed_errors=metrics['confusion_matrix'][0][2],
                validation_loss=metrics['loss'])


def main():
    torch.set_num_threads(CONFIG['cpu_threads'])
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    assert device.type == 'cuda', 'This image experiment expects the configured GPU'
    source_config = json.loads((SOURCE / 'run_config.json').read_text())
    backbone_path = Path(source_config['checkpoint_source'])
    assert digest(backbone_path) == source_config['checkpoint_sha256']
    paths = [SOURCE / 'run_config.json', SOURCE / 'best_matched_image_only.pt',
             SOURCE / 'validation_metrics_matched_image_only.json', SOURCE / 'validation_predictions_matched_image_only.csv',
             SOURCE / 'validation_confusion_matrix_matched_image_only.csv', backbone_path]
    rows = {}
    for split in ['train', 'val']:
        path = SOURCE / f'matched_{split}_samples.csv'
        paths.append(path)
        rows[split] = read_table(path)
        assert all(r['split'] == split for r in rows[split])
        assert len(rows[split]) == len({r['filename'] for r in rows[split]})
        for r in rows[split]:
            path_image = Path(r['image_relpath'])
            assert not path_image.is_absolute() and '..' not in path_image.parts
    assert not {r['farmer_unique_id'] for r in rows['train']} & {r['farmer_unique_id'] for r in rows['val']}
    hashes = {str(p): digest(p) for p in paths}
    weights = ResNet50_Weights.IMAGENET1K_V2
    original_transform = weights.transforms()
    backbone = resnet50(weights=None)
    backbone.fc = nn.Linear(backbone.fc.in_features, 3)
    checkpoint = torch.load(backbone_path, map_location='cpu', weights_only=True)
    assert checkpoint['label_mapping'] == LABELS
    backbone.load_state_dict(checkpoint['model_state_dict'], strict=True)
    backbone.fc = nn.Identity()
    backbone.requires_grad_(False).eval().to(device)
    assert not any(p.requires_grad for p in backbone.parameters())
    record = dict(source_hashes=hashes, training_config=CONFIG, seed=42, baseline='Unchanged first version matched_image_only',
                  original_transform=str(original_transform),
                  original_train_transform='Frozen feature extraction uses Resize short side 232 then CenterCrop224 then ImageNet normalization',
                  original_validation_transform='Same deterministic feature transform as training',
                  upstream_backbone_training='Earlier image_only training used RandomResizedCrop224 scale 0.8 to 1.0 default ratio 0.75 to 1.3333 horizontal flip 0.5 rotation 5 degrees and ImageNet normalization',
                  B_C_transforms='RGB then resize longest side to target with bilinear interpolation preserving aspect ratio to pixel rounding then symmetric mean color padding and ImageNet normalization; no crops',
                  B_C_augmentation='None to match the existing frozen feature M1 control; deterministic full image training and validation preprocessing',
                  padding='Zero in normalized tensor space equivalent to ImageNet channel means before normalization',
                  input_resolutions=dict(A=224, B=224, C=384), extraction_batch_size=EXTRACTION_BATCH,
                  baseline_extraction_batch_size=source_config['feature_batch_size'], num_workers=0,
                  backbone_frozen=True, backbone_retrained=False, original_M1_rerun=False,
                  head_architecture='2048 to 512 ReLU Dropout0.3 to 128 ReLU Dropout0.3 to 3',
                  optimizer='AdamW', loss='Unweighted CrossEntropyLoss', scheduler='None',
                  checkpoint_selection='Validation Macro F1 of damage task only',
                  train_samples=len(rows['train']), validation_samples=len(rows['val']), test_data_accessed=False,
                  torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(), status='running')
    save_json(OUTPUT / 'run_config.json', record)
    baseline_dir = OUTPUT / 'A_original_224'
    baseline_dir.mkdir(exist_ok=False)
    for stem in ['validation_metrics', 'validation_predictions', 'validation_confusion_matrix']:
        suffix = '.json' if stem == 'validation_metrics' else '.csv'
        name = stem + '_matched_image_only' + suffix
        (baseline_dir / name).write_bytes((SOURCE / name).read_bytes())
    results = [collect_metrics('A_original_224', baseline_dir)]
    for name, resolution in [('B_full_image_224', 224), ('C_full_image_384', 384)]:
        run = OUTPUT / name
        run.mkdir(exist_ok=False)
        transform = FullImage(resolution, original_transform.mean, original_transform.std)
        smoke_transform(transform)
        image, _ = CropDataset(rows['train'][:1], Path('.'), transform)[0]
        with torch.inference_mode(), torch.autocast(device_type='cuda'):
            probe = backbone(image.unsqueeze(0).to(device))
        assert probe.shape == (1, 2048) and torch.isfinite(probe).all()
        print(f'SMOKE {name} image {tuple(image.shape)} frozen_features {tuple(probe.shape)} passed', flush=True)
        arrays = {'image': {}}
        for split in ['train', 'val']:
            dataset = CropDataset(rows[split], Path('.'), transform)
            loader = DataLoader(dataset, batch_size=EXTRACTION_BATCH, shuffle=False, num_workers=0,
                                generator=torch.Generator().manual_seed(42))
            parts = []
            started = time.monotonic()
            for step, (images, labels) in enumerate(loader, 1):
                with torch.inference_mode(), torch.autocast(device_type='cuda'):
                    feature = backbone(images.to(device))
                assert feature.shape == (len(images), 2048) and torch.isfinite(feature).all()
                parts.append(feature.float().cpu().numpy())
                if step == 1 or step % 50 == 0 or step == len(loader):
                    print(f'FEATURES {name} {split} {step}/{len(loader)} elapsed {time.monotonic()-started:.1f}s', flush=True)
            values = np.concatenate(parts)
            assert len(values) == len(rows[split])
            arrays['image'][split] = values
            np.savez(run / f'image_features_{split}.npz', features=values,
                     **{f: np.asarray([r[f] for r in rows[split]], dtype=str) for f in METADATA})
        result = train_model('matched_image_only', arrays, rows, run, device, CONFIG)
        save_json(run / 'training_result.json', result)
        results.append(collect_metrics(name, run))
        write(OUTPUT / 'comparison_results.csv', results)
        del arrays, parts, values
    extent_path = Path('analysis/m1_validation_metadata_errors/validation_error_metadata.csv')
    hashes[str(extent_path)] = digest(extent_path)
    extent_rows = read_table(extent_path)
    assert all(r['split'] == 'val' for r in extent_rows)
    extent = {r['filename']: r for r in extent_rows}
    assert set(extent) == {r['filename'] for r in rows['val']} and len(extent) == len(extent_rows)
    strata = []
    for result in results:
        name = result['setup']
        predictions = read_table(OUTPUT / name / 'validation_predictions_matched_image_only.csv')
        assert {r['filename'] for r in predictions} == set(extent)
        buckets = {key: [] for key in ['extent_10', 'extent_20', 'extent_ge_30', 'other_observed_extent', 'missing_extent']}
        for r in predictions:
            assert r['split'] == 'val'
            e = extent[r['filename']]
            assert r['true_label'] == e['true_label'] and r['farmer_unique_id'] == e['farmer_unique_id']
            if int(r['true_label']) != 2:
                continue
            value = e['extent_raw']
            group = 'missing_extent' if value == '' else 'extent_10' if float(value) == 10 else 'extent_20' if float(value) == 20 else 'extent_ge_30' if float(value) >= 30 else 'other_observed_extent'
            buckets[group].append(r)
        for group, selected in buckets.items():
            correct = sum(int(r['predicted_label']) == 2 for r in selected)
            mistakes = sum(int(r['predicted_label']) == 0 for r in selected)
            strata.append(dict(setup=name, extent_group=group, weed_samples=len(selected), correct_weed=correct,
                               weed_recall=correct / len(selected) if selected else '', weed_to_healthy_errors=mistakes,
                               weed_to_healthy_rate=mistakes / len(selected) if selected else ''))
    write(OUTPUT / 'extent_stratified_metrics.csv', strata)
    assert all(digest(Path(p)) == sha for p, sha in hashes.items())
    record.update(status='completed', source_hashes=hashes, original_sources_unchanged=True)
    save_json(OUTPUT / 'run_config.json', record)
    print('FINAL_RESULTS ' + json.dumps(results), flush=True)
    print('EXTENT_STRATA ' + json.dumps(strata), flush=True)


if __name__ == '__main__':
    main()
