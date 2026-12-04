"""Deterministic class-balanced labeled/unlabeled split for CIFAR-10."""
from __future__ import annotations
import json
import os
from typing import Dict, List
import numpy as np


def make_balanced_split(targets: List[int] | np.ndarray, num_labeled: int,
                        num_classes: int = 10, seed: int = 42,
                        include_labeled_in_unlabeled: bool = False) -> Dict:
    targets = np.asarray(targets)
    assert num_labeled % num_classes == 0, "num_labeled must be divisible by num_classes"
    per_class = num_labeled // num_classes
    rng = np.random.RandomState(seed)
    indices_by_class: Dict[str, List[int]] = {}
    labeled: List[int] = []
    for c in range(num_classes):
        idx_c = np.where(targets == c)[0]
        chosen = rng.choice(idx_c, per_class, replace=False).tolist()
        indices_by_class[str(c)] = chosen
        labeled.extend(chosen)
    labeled = sorted(labeled)
    all_idx = list(range(len(targets)))
    if include_labeled_in_unlabeled:
        unlabeled = all_idx
    else:
        s = set(labeled)
        unlabeled = [i for i in all_idx if i not in s]
    return {
        "seed": seed,
        "num_labeled": num_labeled,
        "indices_by_class": indices_by_class,
        "labeled_indices": labeled,
        "unlabeled_indices": unlabeled,
        "include_labeled_in_unlabeled": include_labeled_in_unlabeled,
    }


def save_split(split: Dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(split, f, indent=2)
