import csv
import json
from pathlib import Path

import torch

from src.dataset import LABELS


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def metrics_from_confusion(matrix):
    matrix = matrix.to(torch.float64)
    total = matrix.sum().item()
    result = {"accuracy": matrix.diag().sum().item() / total if total else 0.0}
    classes = {}
    for name, index in LABELS.items():
        true_positive = matrix[index, index].item()
        support = matrix[index].sum().item()
        predicted = matrix[:, index].sum().item()
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        classes[name] = {"precision": precision, "recall": recall, "f1": f1, "support": int(support)}
    result["macro_f1"] = sum(item["f1"] for item in classes.values()) / len(LABELS)
    result["per_class"] = classes
    result["confusion_matrix"] = matrix.to(torch.int64).tolist()
    return result


@torch.inference_mode()
def evaluate(model, loader, criterion, device, amp):
    # Evaluation disables gradients and uses fixed batch normalization statistics
    model.eval()
    matrix = torch.zeros((3, 3), dtype=torch.int64)
    numerator = denominator = 0.0
    predictions = []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(images)
            loss_sum = criterion(logits, labels)
        numerator += loss_sum.item()
        denominator += criterion.weight[labels].sum().item() if criterion.weight is not None else len(labels)
        predicted = logits.argmax(dim=1)
        matrix += torch.bincount((labels * 3 + predicted).cpu(), minlength=9).reshape(3, 3)
        predictions.extend(zip(labels.cpu().tolist(), predicted.cpu().tolist()))
    result = metrics_from_confusion(matrix)
    result["loss"] = numerator / denominator
    return result, predictions


def save_evaluation(output, split, metrics, predictions, rows):
    write_json(output / (split + "_metrics.json"), metrics)
    with (output / (split + "_confusion_matrix.csv")).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_label_predicted_columns"] + list(LABELS))
        for name, values in zip(LABELS, metrics["confusion_matrix"]):
            writer.writerow([name] + values)
    if len(rows) != len(predictions):
        raise ValueError("Prediction count differs from dataset length")
    with (output / (split + "_predictions.csv")).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "split", "true_label", "predicted_label", "true_class", "predicted_class"])
        names = list(LABELS)
        for row, (truth, prediction) in zip(rows, predictions):
            writer.writerow([row["filename"], split, truth, prediction, names[truth], names[prediction]])
