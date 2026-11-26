import copy

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from torch import nn

from ..rng import generator, numpy_generator, seeded, start_dropout_stream


def inner_split(farmers, fraction, seed):
    names = sorted(set(farmers))
    numpy_generator(seed, "folds").shuffle(names)
    held = set(names[:max(1, round(fraction * len(names)))])
    mask = np.array([f in held for f in farmers])
    return np.where(~mask)[0], np.where(mask)[0]


def full_log_loss(y, p, classes):
    return log_loss(y, p, labels=list(range(classes)))


def summary_logistic(x_train, y_train, x_eval, classes, config, **_):
    scaler = StandardScaler().fit(x_train)
    model = LogisticRegression(C=config["logistic_c"], max_iter=3000).fit(scaler.transform(x_train), y_train)
    return model.predict_proba(scaler.transform(x_eval)), dict(c=config["logistic_c"])


def summary_gbdt(x_train, y_train, x_eval, classes, config, farmers, seed):
    fit_index, held_index = inner_split(farmers, config["inner_fraction"], seed)
    params = dict(config["gbdt"], max_iter=config["gbdt_max_iter"], random_state=seed)
    probe = HistGradientBoostingClassifier(**params).fit(x_train[fit_index], y_train[fit_index])
    losses = [full_log_loss(y_train[held_index], p, classes) for p in probe.staged_predict_proba(x_train[held_index])]
    best = int(np.argmin(losses)) + 1
    model = HistGradientBoostingClassifier(**dict(params, max_iter=best)).fit(x_train, y_train)
    return model.predict_proba(x_eval), dict(iterations=best, inner_log_loss=float(min(losses)))


def rocket_features(train_sequences, eval_sequences, config, seed):
    from aeon.transformations.collection.convolution_based import MiniRocket
    mean = train_sequences.mean(axis=(0, 1))
    std = train_sequences.std(axis=(0, 1))
    scale = lambda s: np.ascontiguousarray(((s - mean) / std).transpose(0, 2, 1), dtype=np.float32)
    transform = MiniRocket(n_kernels=config["rocket_kernels"], random_state=seed, n_jobs=config["jobs"])
    transform.fit(scale(train_sequences))
    return transform.transform(scale(train_sequences)), transform.transform(scale(eval_sequences))


def rocket_logistic(train_sequences, y_train, eval_sequences, classes, config, farmers, seed):
    z_train, z_eval = rocket_features(train_sequences, eval_sequences, config, seed)
    scaler = StandardScaler().fit(z_train)
    z_train, z_eval = scaler.transform(z_train), scaler.transform(z_eval)
    fit_index, held_index = inner_split(farmers, config["inner_fraction"], seed)
    scores = {}
    for c in config["rocket_c_grid"]:
        model = LogisticRegression(C=c, max_iter=config["rocket_max_iter"]).fit(z_train[fit_index], y_train[fit_index])
        scores[c] = full_log_loss(y_train[held_index], model.predict_proba(z_train[held_index]), classes)
    best = min(scores, key=scores.get)
    model = LogisticRegression(C=best, max_iter=config["rocket_max_iter"]).fit(z_train, y_train)
    return model.predict_proba(z_eval), dict(c=best, inner_log_loss=scores, features=int(z_train.shape[1]))


class SequenceNet(nn.Module):
    def __init__(self, channels, hidden, classes):
        super().__init__()
        self.lstm = nn.LSTM(channels, hidden, batch_first=True)
        self.head = nn.Linear(hidden, classes)

    def forward(self, x):
        with torch.backends.cudnn.flags(enabled=False):
            _, (hidden, _) = self.lstm(x)
        return self.head(hidden[-1])


@torch.no_grad()
def lstm_probabilities(model, x, device):
    model.eval()
    return torch.cat([model(x[i:i + 1024].to(device)).softmax(1).cpu() for i in range(0, len(x), 1024)]).numpy()


def sequence_lstm(train_sequences, y_train, eval_sequences, classes, config, farmers, seed):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean, std = train_sequences.mean(axis=(0, 1)), train_sequences.std(axis=(0, 1))
    to_tensor = lambda s: torch.tensor((s - mean) / std, dtype=torch.float32)
    x_train, x_eval, y = to_tensor(train_sequences), to_tensor(eval_sequences), torch.tensor(y_train)
    fit_index, held_index = inner_split(farmers, config["inner_fraction"], seed)
    with seeded(seed, "environment"):
        model = SequenceNet(x_train.shape[2], config["lstm_hidden"], classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lstm_learning_rate"], weight_decay=1e-4)
    order, batch = generator(seed, "order"), config["lstm_batch_size"]
    start_dropout_stream(seed)
    best, best_state, stale, history = np.inf, None, 0, []
    fit_tensor = torch.tensor(fit_index)
    for epoch in range(1, config["lstm_max_epochs"] + 1):
        model.train()
        permutation = fit_tensor[torch.randperm(len(fit_tensor), generator=order)]
        for start in range(0, len(permutation), batch):
            index = permutation[start:start + batch]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x_train[index].to(device)), y[index].to(device))
            loss.backward()
            optimizer.step()
        held = full_log_loss(y_train[held_index], lstm_probabilities(model, x_train[held_index], device), classes)
        history.append(held)
        if held < best:
            best, best_state, stale = held, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if stale >= config["lstm_patience"]:
            break
    model.load_state_dict(best_state)
    return lstm_probabilities(model, x_eval, device), dict(best_epoch=int(np.argmin(history)) + 1,
                                                           inner_log_loss=float(best), epochs_run=len(history))


def shuffle_days(sequences, seed):
    rng = numpy_generator(seed, "shuffle_environment")
    order = np.stack([rng.permutation(sequences.shape[1]) for _ in range(len(sequences))])
    return np.take_along_axis(sequences, order[:, :, None], axis=1)
