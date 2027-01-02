"""Deterministic, offline smoke datasets; real datasets remain the interactive default."""
import os
import numpy as np
CI = os.getenv("NOTEBOOK_CI") == "1"

def ci_epochs(n):
    return min(n, 1) if CI else n

def load_dataset(dataset, **kwargs):
    if not CI:
        return dataset.load_data(**kwargs)
    name = dataset.__name__.split(".")[-1]
    rng = np.random.default_rng(42)
    print(f"Offline CI fixture: {name}; not a benchmark dataset")
    if name == "imdb":
        def sample(n):
            return [rng.integers(3, min(kwargs.get("num_words", 1000), 1000), 30).tolist() for _ in range(n)], np.arange(n) % 2
    else:
        shape = (32, 32, 3) if name == "cifar10" else (28, 28)
        def sample(n):
            labels = np.arange(n) % 10
            images = rng.integers(0, 60, (n, *shape), dtype=np.uint8)
            for i, label in enumerate(labels):
                images[i, label:label+3] += 150
            return images, labels[:, None] if name == "cifar10" else labels
    return sample(128), sample(64)
