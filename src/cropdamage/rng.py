import os
import random
import zlib
from contextlib import contextmanager

import numpy as np
import torch

STREAMS = ("classifier", "environment", "order", "dropout", "folds", "bootstrap", "shuffle_environment")


def stream_seed(seed, stream):
    if stream not in STREAMS:
        raise ValueError(f"Unknown random stream {stream}")
    return int(np.random.SeedSequence([int(seed), zlib.crc32(stream.encode())]).generate_state(1)[0])


def generator(seed, stream):
    return torch.Generator().manual_seed(stream_seed(seed, stream))


def numpy_generator(seed, stream):
    return np.random.default_rng(stream_seed(seed, stream))


@contextmanager
def seeded(seed, stream):
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        torch.manual_seed(stream_seed(seed, stream))
        yield


def deterministic(threads=4):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(threads)


def start_dropout_stream(seed):
    value = stream_seed(seed, "dropout")
    random.seed(value)
    torch.manual_seed(value)
