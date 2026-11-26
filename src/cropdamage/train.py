import copy
import hashlib

import numpy as np
import torch
from torch import nn

from .metrics import evaluate
from .rng import generator, start_dropout_stream

SAMPLERS = ("natural", "weighted_loss", "weighted_replacement")


@torch.no_grad()
def predict(model, image, environment, device, batch_size=128):
    model.eval()
    blocks = []
    for start in range(0, len(image), batch_size):
        logits = model(image[start:start + batch_size].to(device), environment[start:start + batch_size].to(device))
        blocks.append(logits.float().softmax(1).cpu())
    return torch.cat(blocks).numpy()


def epoch_order(n, sampler, weights, order_generator, legacy=False):
    if legacy:
        if sampler != "natural":
            raise ValueError("Legacy random number handling only reproduces natural shuffled sampling")
        torch.empty((), dtype=torch.int64).random_(generator=order_generator)
        order = torch.randperm(n, generator=order_generator)
        torch.randperm(n, generator=order_generator)
        return order
    if sampler == "weighted_replacement":
        return torch.multinomial(weights, n, replacement=True, generator=order_generator)
    return torch.randperm(n, generator=order_generator)


def fit(model, train, selection, config, seed, device, weights=None):
    sampler = config.get("sampler", "natural")
    if sampler not in SAMPLERS or (sampler != "natural") != (weights is not None):
        raise ValueError("Sample weights are required exactly for weighted samplers")
    image, environment, labels = train
    model = model.to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    batch, legacy = config["batch_size"], config.get("rng") == "legacy"
    if legacy:
        order_generator = torch.Generator().manual_seed(seed)
    else:
        order_generator = generator(seed, "order")
        start_dropout_stream(seed)
    best, best_state, best_epoch, stale, history = -np.inf, None, 0, 0, []
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        order = epoch_order(len(labels), sampler, weights, order_generator, legacy)
        digest, total = hashlib.sha256(), 0.0
        for start in range(0, len(order), batch):
            index = order[start:start + batch]
            digest.update(index.numpy().astype(np.int64).tobytes())
            optimizer.zero_grad(set_to_none=True)
            logits = model(image[index].to(device), environment[index].to(device))
            if sampler == "weighted_loss":
                losses = nn.functional.cross_entropy(logits, labels[index].to(device), reduction="none")
                loss = (losses * weights[index].to(device)).sum() / len(index)
            else:
                loss = nn.functional.cross_entropy(logits, labels[index].to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non finite training loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
        scores = evaluate(selection[2].numpy(), predict(model, selection[0], selection[1], device, batch))
        history.append(dict(epoch=epoch, train_loss=total / len(order), selection_loss=scores["log_loss"],
                            selection_accuracy=scores["accuracy"], selection_macro_f1=scores["macro_f1"],
                            batch_order_sha256=digest.hexdigest()))
        if scores["macro_f1"] > best:
            best, best_epoch, stale = scores["macro_f1"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        print("EPOCH", epoch, round(scores["macro_f1"], 6), "best", best_epoch, flush=True)
        if stale >= config["patience"]:
            break
    model.load_state_dict(best_state)
    return model, dict(best_epoch=best_epoch, epochs_run=len(history), best_selection_macro_f1=best), history
