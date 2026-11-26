from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import BaseClassifier


@dataclass
class Split:
    feature: int
    kind: str
    gain: float
    gain_ratio: float
    threshold: float | None = None
    values: np.ndarray | None = None
    branch_fractions: np.ndarray | None = None

    @property
    def n_branches(self) -> int:
        if self.kind == "numeric":
            return 2
        return len(self.values)

    def branch_of(self, value: float) -> int | None:
        if np.isnan(value):
            return None
        if self.kind == "numeric":
            return 0 if value <= self.threshold else 1
        position = int(np.searchsorted(self.values, value))
        if position < len(self.values) and self.values[position] == value:
            return position
        return None


@dataclass
class Node:
    class_weights: np.ndarray
    split: Split | None = None
    children: list[Node] = field(default_factory=list)
    depth: int = 0

    @property
    def is_leaf(self) -> bool:
        return self.split is None


def entropy(class_weights: np.ndarray) -> float:
    weights = np.asarray(class_weights, dtype=float)
    total = weights.sum()
    if total <= 0:
        return 0.0
    proportions = weights[weights > 0] / total
    return max(0.0, float(-np.sum(proportions * np.log2(proportions))))


def split_criteria(
    branch_class_weights: np.ndarray,
    missing_class_weights: np.ndarray,
) -> tuple[float, float]:
    branches = np.asarray(branch_class_weights, dtype=float)
    missing = np.asarray(missing_class_weights, dtype=float)

    branch_totals = branches.sum(axis=1)
    known_total = branch_totals.sum()
    missing_total = missing.sum()
    total = known_total + missing_total
    if known_total <= 0:
        return 0.0, 0.0

    known_fraction = known_total / total
    remainder = sum(
        (branch_total / known_total) * entropy(branch)
        for branch, branch_total in zip(branches, branch_totals)
        if branch_total > 0
    )
    gain = known_fraction * (entropy(branches.sum(axis=0)) - remainder)
    gain = max(0.0, float(gain))

    group_totals = branch_totals[branch_totals > 0]
    if missing_total > 0:
        group_totals = np.append(group_totals, missing_total)
    split_info = entropy(group_totals)
    if split_info <= 0:
        return gain, 0.0
    return gain, float(gain / split_info)


class C45DecisionTree(BaseClassifier):
    def __init__(self):
        pass

    def fit(self, X: np.ndarray, y: np.ndarray) -> "C45DecisionTree":
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError
