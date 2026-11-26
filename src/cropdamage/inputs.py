import numpy as np
import torch

from .data.weather import build_sequences, summarize

KINDS = ("none", "sequence", "summary")


def environment_values(rows, raw, spec):
    kind = spec.get("type", "none")
    if kind == "none":
        return np.zeros((len(rows), 1)), dict(type="none", rule="Placeholder column never read by zero fusion")
    if kind not in KINDS:
        raise ValueError(f"Unknown environment input type {kind}")
    channels = spec["channels"] if kind == "sequence" else sorted({s[0] for s in spec["specs"]})
    length = spec.get("length", 30) if kind == "sequence" else max(s[2] for s in spec["specs"])
    sequences, report = build_sequences(rows, raw, channels, length)
    if report["samples_with_missing_days"]:
        raise ValueError(f"Missing weather days for {report['samples_with_missing_days']} samples see report")
    report["type"] = kind
    if kind == "sequence":
        return sequences, report
    values, names = summarize(sequences, channels, [tuple(s) for s in spec["specs"]])
    report["summary_features"] = names
    return values, report


def standardize(values, fit_index):
    axes = (0, 1) if values.ndim == 3 else (0,)
    fitted = values[fit_index]
    mean, std = fitted.mean(axis=axes), fitted.std(axis=axes)
    if not (std > 0).all():
        raise ValueError("Constant environment input in the fitting rows")
    scaled = torch.tensor((values - mean) / std, dtype=torch.float32)
    return scaled, dict(mean=np.atleast_1d(mean).tolist(), std=np.atleast_1d(std).tolist(), ddof=0,
                        fit="Rows used for training in the current fold only")


def environment_tensor(values, report, fit_index):
    if report["type"] == "none":
        return torch.zeros(len(values), 1), dict(rule="No scaling")
    return standardize(values, fit_index)
