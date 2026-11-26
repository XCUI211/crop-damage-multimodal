from collections import Counter, defaultdict

import numpy as np

from .metrics import evaluate
from .rng import numpy_generator


def fixed_split(rows, train="train", evaluation="val"):
    train_index = [i for i, r in enumerate(rows) if r["split"] == train]
    evaluation_index = [i for i, r in enumerate(rows) if r["split"] == evaluation]
    return [dict(fold="fixed", train=train_index, selection=evaluation_index, evaluation=evaluation_index)]


def farmer_folds(rows, k, seed):
    counts = Counter(r["farmer_unique_id"] for r in rows)
    farmers = sorted(counts)
    numpy_generator(seed, "folds").shuffle(farmers)
    sizes, assignment = [0] * k, {}
    for farmer in sorted(farmers, key=lambda f: -counts[f]):
        target = min(range(k), key=lambda j: (sizes[j], j))
        assignment[farmer] = target
        sizes[target] += counts[farmer]
    return assignment


def grouped_cross_validation(rows, k, seed, selection_fraction, upstream_splits):
    leaked = Counter(r["split"] for r in rows if r["split"] in upstream_splits)
    if leaked:
        raise ValueError(f"Evaluation would include images used to train frozen upstream models {dict(leaked)}")
    assignment = farmer_folds(rows, k, seed)
    folds = []
    for fold in range(k):
        evaluation = [i for i, r in enumerate(rows) if assignment[r["farmer_unique_id"]] == fold]
        rest = sorted({r["farmer_unique_id"] for r in rows if assignment[r["farmer_unique_id"]] != fold})
        numpy_generator(seed + fold + 1, "folds").shuffle(rest)
        held = set(rest[:max(1, round(selection_fraction * len(rest)))])
        selection = [i for i, r in enumerate(rows) if r["farmer_unique_id"] in held]
        train = [i for i, r in enumerate(rows) if assignment[r["farmer_unique_id"]] != fold
                 and r["farmer_unique_id"] not in held]
        folds.append(dict(fold=fold, train=train, selection=selection, evaluation=evaluation))
    return folds


def check_folds(rows, folds):
    for fold in folds:
        farmers = {name: {rows[i]["farmer_unique_id"] for i in fold[name]} for name in ("train", "selection", "evaluation")}
        if farmers["train"] & farmers["evaluation"] or farmers["train"] & farmers["selection"]:
            raise ValueError(f"Farmer overlap inside fold {fold['fold']}")
        if fold["fold"] != "fixed" and farmers["selection"] & farmers["evaluation"]:
            raise ValueError(f"Selection and evaluation farmers overlap in fold {fold['fold']}")


def farmer_bootstrap(labels, farmers, probabilities_a, probabilities_b=None, metric="macro_f1", repeats=2000, seed=42):
    groups = defaultdict(list)
    for i, farmer in enumerate(farmers):
        groups[farmer].append(i)
    names, rng, values = sorted(groups), numpy_generator(seed, "bootstrap"), []
    for _ in range(repeats):
        index = np.concatenate([groups[names[j]] for j in rng.integers(0, len(names), len(names))])
        value = evaluate(labels[index], probabilities_a[index])[metric]
        if probabilities_b is not None:
            value = evaluate(labels[index], probabilities_b[index])[metric] - value
        values.append(value)
    low, high = np.percentile(values, [2.5, 97.5])
    point = evaluate(labels, probabilities_a)[metric]
    if probabilities_b is not None:
        point = evaluate(labels, probabilities_b)[metric] - point
    return dict(metric=metric, point=float(point), low=float(low), high=float(high), repeats=repeats,
                clusters=len(names), definition="b minus a" if probabilities_b is not None else "a")
