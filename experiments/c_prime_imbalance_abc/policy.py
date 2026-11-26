from collections import Counter

import numpy as np
import torch


def group_policy(rows, power=0.5, cap=3.0, minimum=20):
    counts = Counter((r["growth_stage"], r["target_class"]) for r in rows)
    result, group_weights = [], {}
    for stage in sorted({key[0] for key in counts}):
        keys = sorted(key for key in counts if key[0] == stage)
        sizes = np.array([counts[key] for key in keys], dtype=np.float64)
        protected = sizes < minimum
        raw = (sizes.sum() / (len(keys) * sizes)) ** power

        def scaled(factor):
            return np.where(protected, 1.0, np.minimum(cap, factor * raw))

        low, high = 0.0, 1.0
        while np.dot(sizes, scaled(high)) < sizes.sum():
            high *= 2
        for _ in range(80):
            middle = (low + high) / 2
            if np.dot(sizes, scaled(middle)) < sizes.sum():
                low = middle
            else:
                high = middle
        weights = scaled((low + high) / 2)
        assert abs(np.dot(sizes, weights) / sizes.sum() - 1) < 1e-10
        for key, count, weight, is_protected in zip(keys, sizes, weights, protected):
            group_weights[key] = float(weight)
            result.append(dict(growth_stage=stage, target_class=key[1], train_count=int(count),
                               train_farmers=len({r["farmer_unique_id"] for r in rows
                                                  if (r["growth_stage"], r["target_class"]) == key}),
                               raw_inverse_frequency=float(raw[keys.index(key)]),
                               loss_weight=float(weight), expected_draws_per_image=float(weight),
                               expected_group_draws=float(count * weight), rare_group_protected=bool(is_protected)))
    sample_weights = torch.tensor([group_weights[(r["growth_stage"], r["target_class"])] for r in rows], dtype=torch.float64)
    assert abs(sample_weights.mean().item() - 1) < 1e-10
    assert sample_weights.max() <= cap + 1e-10
    return sample_weights, result


def training_loss(logits, targets, weights=None):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    return losses.mean() if weights is None else (losses * weights).mean()
