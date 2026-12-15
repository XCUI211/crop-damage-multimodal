# Repeat single seed matched comparisons over several seeds on validation only
# d is C prime versus D with 10 day mean dewpoint
# e is C prime versus E prime with 30 day minimum temperature
# shuffled is C prime versus I with weather sequences permuted across samples
# The frozen C embedding the classifier and the optimizer follow the earlier
# single seed scripts so seed 42 must reproduce the earlier validation numbers
# The test split is never opened
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, csv, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

NAMES = ['healthy', 'drought', 'weed']
IMAGE_DIR = 'results/image_resolution_ablation/C_full_image_384'
ENV_TABLE = 'analysis/era5_integration_statistics/outputs/era5_enriched_samples.csv'
SEQUENCE_DIR = 'results/c_prime_i_lstm_controlled'
TABULAR = {'d': ('era5_dewpoint_mean_10d_c', 'D', 'results/c_prime_d_controlled'),
           'e': ('era5_temperature_min_30d_c', 'E_prime', 'results/c_prime_e_controlled')}
SHUFFLED_REFERENCE = 'results/i_shuffled_weather_control'


def set_seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    torch.use_deterministic_algorithms(True)


def metrics(y, p):
    report = classification_report(y, p, labels=[0, 1, 2], target_names=NAMES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, p, labels=[0, 1, 2])
    result = dict(accuracy=accuracy_score(y, p), macro_f1=f1_score(y, p, labels=[0, 1, 2], average='macro'))
    for name in NAMES:
        for key in ['precision', 'recall', 'f1-score']:
            result[name + '_' + key.replace('-score', '')] = report[name][key]
    return result, cm


class WeatherLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=2, hidden_size=32, num_layers=1, batch_first=True)
        self.projection = nn.Linear(32, 16)

    def forward(self, weather):
        with torch.backends.cudnn.flags(enabled=False):
            _, (hidden, _) = self.lstm(weather)
        return self.projection(hidden[-1])


class Fusion(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.environment = nn.Sequential(nn.Linear(n, 16), nn.ReLU())
        self.classifier = nn.Sequential(nn.Linear(144, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 3))
        self.zero_environment = False

    def forward(self, x, w):
        environmental = x.new_zeros((len(x), 16)) if self.zero_environment else self.environment(w)
        return self.classifier(torch.cat([x, environmental], dim=1))


def load_image_features(root):
    source = root / IMAGE_DIR
    checkpoint = torch.load(source / 'best_matched_image_only.pt', map_location='cpu', weights_only=True)
    assert checkpoint['best_epoch'] == 3 and checkpoint['label_mapping'] == dict(zip(NAMES, range(3)))
    head = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(), nn.Dropout(.3), nn.Linear(512, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 3))
    head.load_state_dict(checkpoint['model_state_dict'], strict=True)
    head.requires_grad_(False).eval()
    data = {}
    for split in ['train', 'val']:
        cache = np.load(source / f'image_features_{split}.npz', allow_pickle=False)
        names = cache['filename'].astype(str)
        assert len(set(names)) == len(names) and (cache['split'] == split).all()
        with torch.no_grad():
            embedding = head[:-1](torch.tensor(cache['features'], dtype=torch.float32)).detach()
        labels = cache['target_class'].astype(str)
        data[split] = dict(names=names, farmer=cache['farmer_unique_id'].astype(str), labels=labels, x=embedding,
                           y=torch.tensor([NAMES.index(c) for c in labels]))
    assert not set(data['train']['farmer']) & set(data['val']['farmer'])
    return data


def attach_tabular_weather(data, root, feature):
    with (root / ENV_TABLE).open(encoding='utf-8-sig', newline='') as f:
        env = pd.DataFrame(r for r in csv.DictReader(f) if r['existing_split'] in ['train', 'val'])
    assert env.filename.is_unique
    env = env.set_index('filename')
    for split, d in data.items():
        rows = env.loc[d['names']]
        assert (rows.existing_split == split).all() and np.array_equal(rows.target_class, d['labels'])
        d['weather'] = rows[[feature]].astype(float).to_numpy()
        assert np.isfinite(d['weather']).all()
    mean, std = data['train']['weather'].mean(0), data['train']['weather'].std(0)
    assert (std > 0).all()
    for d in data.values():
        d['weather'] = torch.tensor((d['weather'] - mean) / std, dtype=torch.float32)


def attach_shuffled_sequences(data, root):
    for split, d in data.items():
        cached = np.load(root / SEQUENCE_DIR / f'sequences_{split}.npz', allow_pickle=False)
        assert np.array_equal(cached['filename'], d['names'])
        d['weather'] = cached['sequences']
    mean = data['train']['weather'].astype(np.float64).mean(axis=(0, 1))
    std = data['train']['weather'].astype(np.float64).std(axis=(0, 1))
    streams = np.random.SeedSequence(42).spawn(2)
    for (split, d), stream in zip(data.items(), streams):
        permutation = np.random.default_rng(stream).permutation(len(d['names']))
        scaled = torch.tensor((d['weather'] - mean) / std, dtype=torch.float32)
        d['weather'] = scaled[permutation].clone()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    probs, ys = [], []
    for x, w, y in loader:
        probs.append(model(x.to(device), w.to(device)).softmax(1).cpu().numpy())
        ys.append(y.numpy())
    prob, y = np.concatenate(probs), np.concatenate(ys)
    result, cm = metrics(y, prob.argmax(1))
    return result, cm, prob


def build_model(comparison, name, n_features):
    model = Fusion(n_features if comparison != 'shuffled' else 1)
    if comparison == 'shuffled':
        with torch.random.fork_rng(devices=[]):
            model.environment = WeatherLSTM()
    model.zero_environment = name == 'C_prime'
    if model.zero_environment:
        model.environment.requires_grad_(False)
    return model


def train_one(comparison, name, current_seed, data, device, run_dir):
    set_seed(current_seed)
    n_features = data['train']['weather'].shape[1]
    loaders = {split: DataLoader(TensorDataset(d['x'], d['weather'], d['y']), batch_size=128, shuffle=split == 'train',
                                 num_workers=0, generator=torch.Generator().manual_seed(current_seed))
               for split, d in data.items()}
    model = build_model(comparison, name, n_features).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001, weight_decay=.0001)
    best, stale, best_state, history = -1, 0, None, []
    for epoch in range(1, 31):
        model.train()
        for x, w, y in loaders['train']:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x.to(device), w.to(device)), y.to(device))
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
        m, _, _ = evaluate(model, loaders['val'], device)
        history.append(dict(epoch=epoch, validation_macro_f1=m['macro_f1']))
        if m['macro_f1'] > best:
            best, best_epoch, stale = m['macro_f1'], epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        print(name, current_seed, epoch, round(m['macro_f1'], 6), 'best', best_epoch, flush=True)
        if stale >= 5:
            break
    model.load_state_dict(best_state)
    m, cm, prob = evaluate(model, loaders['val'], device)
    assert abs(m['macro_f1'] - best) < 1e-12
    m.update(model=name, seed=current_seed, best_epoch=best_epoch, epochs_run=epoch)
    run_dir.mkdir(parents=True)
    pd.DataFrame(history).to_csv(run_dir / 'training_history.csv', index=False)
    pred = pd.DataFrame(dict(filename=data['val']['names'], farmer_unique_id=data['val']['farmer'],
                             true_label=data['val']['y'].numpy(), predicted_label=prob.argmax(1)))
    for i, c in enumerate(NAMES):
        pred['probability_' + c] = prob[:, i]
    pred.to_csv(run_dir / 'validation_predictions.csv', index=False)
    return m


def reference_macro_f1(root, comparison, treatment):
    if comparison == 'shuffled':
        path, name = root / SHUFFLED_REFERENCE / 'comparison_results.csv', 'I_shuffled'
    else:
        path, name = root / TABULAR[comparison][2] / 'comparison_results.csv', treatment
    table = pd.read_csv(path).set_index('model')
    return float(table.loc['C_prime', 'macro_f1']), float(table.loc[name, 'macro_f1'])


def summarize(table, treatment, out, reference):
    wide = table.pivot(index='seed', columns='model', values='macro_f1')
    delta = (wide[treatment] - wide['C_prime']).rename('delta_macro_f1')
    delta.to_csv(out / 'paired_seed_differences.csv')
    rows = []
    for model in ['C_prime', treatment]:
        rows.append(dict(model=model, mean_macro_f1=wide[model].mean(), std_macro_f1=wide[model].std(ddof=1)))
    pd.DataFrame(rows).to_csv(out / 'summary_mean_std.csv', index=False)
    reproduced = dict(c_prime_seed42_difference=float(wide.loc[42, 'C_prime'] - reference[0]),
                      treatment_seed42_difference=float(wide.loc[42, treatment] - reference[1]))
    summary = dict(treatment=treatment, seeds=[int(s) for s in wide.index], mean_delta=float(delta.mean()),
                   std_delta=float(delta.std(ddof=1)), treatment_higher_on=int((delta > 0).sum()),
                   treatment_lower_on=int((delta < 0).sum()), seed42_reproduction=reproduced)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--comparison', choices=['d', 'e', 'shuffled'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 2024, 3407, 9999])
    args = parser.parse_args()
    assert not args.out.exists(), 'Refusing overwrite'
    args.out.mkdir(parents=True)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = load_image_features(args.root)
    if args.comparison == 'shuffled':
        attach_shuffled_sequences(data, args.root)
        treatment = 'I_shuffled'
    else:
        attach_tabular_weather(data, args.root, TABULAR[args.comparison][0])
        treatment = TABULAR[args.comparison][1]
    results = []
    for current_seed in args.seeds:
        for name in ['C_prime', treatment]:
            results.append(train_one(args.comparison, name, current_seed, data, device, args.out / f'{name}_seed_{current_seed}'))
            pd.DataFrame(results).to_csv(args.out / 'per_seed_results.csv', index=False)
    summarize(pd.DataFrame(results), treatment, args.out, reference_macro_f1(args.root, args.comparison, treatment))


if __name__ == '__main__':
    main()
