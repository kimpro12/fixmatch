"""CIFAR-10 dataset + GPU-optimized dataloader construction."""
from __future__ import annotations
import math as _math
from typing import Dict
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

from .transforms import weak_transform, strong_transform, eval_transform

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]


class UnlabeledWrapper(torch.utils.data.Dataset):
    """Returns (weak_view, strong_view, ground_truth_label).

    gt label is for ANALYSIS ONLY, never for training loss.
    """

    def __init__(self, base: CIFAR10, indices, weak_tf, strong_tf):
        self.base = base
        self.indices = list(indices)
        self.weak_tf = weak_tf
        self.strong_tf = strong_tf

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        img, label = self.base[idx]  # base has transform=None -> PIL image
        return self.weak_tf(img), self.strong_tf(img), label


def build_loaders(cfg: Dict, labeled_indices, unlabeled_indices, pin_memory: bool = False):
    root = cfg["data"].get("root", "./data")
    bs_l = cfg["training"]["batch_size_labeled"]
    mu = cfg["training"].get("mu", 7)
    bs_u = bs_l * mu
    nw = cfg["data"].get("num_workers", 4)
    subset_train = cfg["data"].get("subset_train", None)
    subset_test = cfg["data"].get("subset_test", None)

    weak_tf = weak_transform()
    strong_tf = strong_transform()
    eval_tf = eval_transform()

    # base train without transform for index access (PIL)
    base_train = CIFAR10(root=root, train=True, download=True, transform=None)
    # labeled dataset: apply weak transform
    labeled_base = CIFAR10(root=root, train=True, download=False, transform=weak_tf)

    if subset_train is not None:
        # Restrict only the large unlabeled pool + keep ALL labeled (250 imgs
        # is cheap; filtering labeled by index could leave < 1 batch).
        unlabeled_indices = [i for i in unlabeled_indices if i < subset_train]
        if len(unlabeled_indices) == 0:
            unlabeled_indices = list(range(min(subset_train, len(base_train))))
    # Guard: pool smaller than batch would make drop_last loader empty and
    # hang the cycling iterator -> tile indices to fill at least one batch.
    if len(labeled_indices) < bs_l:
        labeled_indices = (list(labeled_indices) * _math.ceil(bs_l / max(len(labeled_indices), 1)))[:bs_l]
    if len(unlabeled_indices) < bs_u:
        unlabeled_indices = (list(unlabeled_indices) * _math.ceil(bs_u / max(len(unlabeled_indices), 1)))[:bs_u]

    labeled_ds = Subset(labeled_base, labeled_indices)
    unlabeled_ds = UnlabeledWrapper(base_train, unlabeled_indices, weak_tf, strong_tf)

    test_ds_full = CIFAR10(root=root, train=False, download=True, transform=eval_tf)
    if subset_test is not None:
        test_ds = Subset(test_ds_full, list(range(min(subset_test, len(test_ds_full)))))
    else:
        test_ds = test_ds_full

    loader_kwargs = dict(
        num_workers=nw,
        pin_memory=pin_memory,
        persistent_workers=(nw > 0),
    )
    if nw > 0:
        loader_kwargs["prefetch_factor"] = 2

    labeled_loader = DataLoader(labeled_ds, batch_size=bs_l, shuffle=True,
                                drop_last=True, **loader_kwargs)
    unlabeled_loader = DataLoader(unlabeled_ds, batch_size=bs_u, shuffle=True,
                                  drop_last=True, **loader_kwargs)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, **loader_kwargs)
    return labeled_loader, unlabeled_loader, test_loader
