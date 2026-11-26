import numpy as np

from .data.cohort import CLASSES

EPSILON = 1e-12


def confusion(labels, predictions, classes=len(CLASSES)):
    return np.bincount(np.asarray(labels) * classes + np.asarray(predictions), minlength=classes * classes).reshape(
        classes, classes)


def from_confusion(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    total = matrix.sum()
    result = dict(samples=int(total), accuracy=float(np.trace(matrix) / total) if total else float("nan"))
    f1s = []
    for i, name in enumerate(CLASSES):
        tp, support, predicted = matrix[i, i], matrix[i].sum(), matrix[:, i].sum()
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if support and precision + recall else 0.0
        result.update({f"{name}_precision": float(precision), f"{name}_recall": float(recall),
                       f"{name}_f1": float(f1) if support else float("nan"), f"{name}_support": int(support)})
        if support:
            f1s.append(f1)
    result["macro_f1"] = float(np.mean(f1s)) if f1s else float("nan")
    for i, true in enumerate(CLASSES):
        for j, predicted in enumerate(CLASSES):
            if i != j:
                result[f"{true}_to_{predicted}"] = int(matrix[i, j])
    return result


def log_loss(labels, probabilities):
    picked = np.asarray(probabilities, dtype=np.float64)[np.arange(len(labels)), np.asarray(labels)]
    return float(-np.log(np.clip(picked, EPSILON, 1.0)).mean())


def evaluate(labels, probabilities):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    result = from_confusion(confusion(labels, probabilities.argmax(1)))
    result["log_loss"] = log_loss(labels, probabilities)
    return result


def group_metrics(labels, probabilities, groups):
    groups = np.asarray(groups)
    return {g: evaluate(np.asarray(labels)[groups == g], np.asarray(probabilities)[groups == g])
            for g in sorted(set(groups.tolist()))}
