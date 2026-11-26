from collections import defaultdict

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..metrics import evaluate
from ..protocols import farmer_folds
from ..rng import numpy_generator

METRICS = ("log_loss", "macro_f1", "accuracy")


def learner(name, config, seed):
    if name == "logistic":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=config["logistic_c"], max_iter=3000))
    if name == "gbdt":
        return HistGradientBoostingClassifier(**dict(config["gbdt"], random_state=seed))
    raise ValueError(f"Unknown stacking learner {name}")


def cross_fitted(x, y, farmers, name, config):
    rows = [dict(farmer_unique_id=f) for f in farmers]
    total = np.zeros((len(y), 3))
    for repeat in range(config["repeats"]):
        assignment = farmer_folds(rows, config["folds"], repeat)
        fold = np.array([assignment[f] for f in farmers])
        for k in range(config["folds"]):
            train, test = fold != k, fold == k
            model = learner(name, config, repeat).fit(x[train], y[train])
            probabilities = np.zeros((test.sum(), 3))
            probabilities[:, model.classes_] = model.predict_proba(x[test])
            total[test] += probabilities
    return total / config["repeats"]


def permutations(n, count, seed):
    rng = numpy_generator(seed, "shuffle_environment")
    return [rng.permutation(n) for _ in range(count)]


def stack_all(image_logits, environment_sets, y, farmers, config):
    predictions, records = {}, []
    for name in config["learners"]:
        predictions[(name, "image_only", "real")] = cross_fitted(image_logits, y, farmers, name, config)
        for env_name, env in environment_sets.items():
            real = cross_fitted(np.concatenate([image_logits, env], axis=1), y, farmers, name, config)
            shuffled = np.mean([cross_fitted(np.concatenate([image_logits, env[p]], axis=1), y, farmers, name, config)
                                for p in permutations(len(y), config["sample_shuffles"], config["seed"])], axis=0)
            predictions[(name, env_name, "real")] = real
            predictions[(name, env_name, "sample_shuffled")] = shuffled
            print("STACK", name, env_name, flush=True)
    for (name, env_name, variant), p in predictions.items():
        records.append(dict(learner=name, environment=env_name, variant=variant, **evaluate(y, p)))
    return predictions, records


def bootstrap_indices(farmers, repeats, seed):
    groups = defaultdict(list)
    for i, f in enumerate(farmers):
        groups[f].append(i)
    names = sorted(groups)
    rng = numpy_generator(seed, "bootstrap")
    return [np.concatenate([groups[names[j]] for j in rng.integers(0, len(names), len(names))]) for _ in range(repeats)]


def paired(y, a, b, replicates, mask=None):
    if mask is not None:
        y, a, b = y[mask], a[mask], b[mask]
        keep = np.flatnonzero(mask)
        position = -np.ones(len(mask), dtype=np.int64)
        position[keep] = np.arange(len(keep))
        replicates = [position[r][position[r] >= 0] for r in replicates]
    point = {m: evaluate(y, b)[m] - evaluate(y, a)[m] for m in METRICS}
    draws = defaultdict(list)
    for index in replicates:
        sa, sb = evaluate(y[index], a[index]), evaluate(y[index], b[index])
        for m in METRICS:
            draws[m].append(sb[m] - sa[m])
    result = dict(samples=int(len(y)))
    for m in METRICS:
        low, high = np.percentile(draws[m], [2.5, 97.5])
        result.update({f"{m}_difference": point[m], f"{m}_low": float(low), f"{m}_high": float(high)})
    return result


def comparisons(predictions, y, farmers, image_probabilities, config):
    replicates = bootstrap_indices(farmers, config["bootstrap"], config["seed"])
    low_confidence = image_probabilities.max(axis=1) < config["low_confidence_threshold"]
    rows = []
    for (name, env_name, variant), p in predictions.items():
        if env_name == "image_only" or variant != "real":
            continue
        base, control = predictions[(name, "image_only", "real")], predictions[(name, env_name, "sample_shuffled")]
        for subset, mask in (("all", None), ("low_confidence", low_confidence)):
            rows.append(dict(learner=name, environment=env_name, subset=subset, reference="image_only",
                             **paired(y, base, p, replicates, mask)))
            rows.append(dict(learner=name, environment=env_name, subset=subset, reference="sample_shuffled",
                             **paired(y, control, p, replicates, mask)))
    return rows, int(low_confidence.sum())
