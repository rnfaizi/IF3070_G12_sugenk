from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .base import BaseClassifier

FEATURE_KINDS = ("numeric", "categorical")
EPSILON = 1e-12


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


def best_categorical_split(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    n_classes: int,
    min_samples_leaf: float,
) -> Split | None:
    known = ~np.isnan(x)
    values = np.unique(x[known])
    if len(values) < 2:
        return None

    branch_of_known = np.searchsorted(values, x[known])
    y_known = y[known]
    w_known = w[known]
    branch_class_weights = np.zeros((len(values), n_classes))
    np.add.at(branch_class_weights, (branch_of_known, y_known), w_known)
    missing_class_weights = np.bincount(
        y[~known], weights=w[~known], minlength=n_classes
    ).astype(float)

    branch_totals = branch_class_weights.sum(axis=1)
    if np.count_nonzero(branch_totals >= min_samples_leaf) < 2:
        return None

    gain, gain_ratio = split_criteria(branch_class_weights, missing_class_weights)
    if gain <= 0:
        return None

    return Split(
        feature=-1,
        kind="categorical",
        gain=gain,
        gain_ratio=gain_ratio,
        values=values,
        branch_fractions=branch_totals / branch_totals.sum(),
    )


class C45DecisionTree(BaseClassifier):
    def __init__(
        self,
        feature_types: list[str] | None = None,
        max_depth: int | None = None,
        min_samples_split: float = 2,
        min_samples_leaf: float = 2,
        laplace_alpha: float = 1.0,
        prune: bool = True,
        confidence: float = 0.25,
    ):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.laplace_alpha = laplace_alpha
        self.prune = prune
        self.confidence = confidence

    def get_params(self) -> dict:
        return {
            "feature_types": self.feature_types,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "laplace_alpha": self.laplace_alpha,
            "prune": self.prune,
            "confidence": self.confidence,
        }

    def fit(self, X: np.ndarray, y: np.ndarray) -> "C45DecisionTree":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X harus berbentuk 2 dimensi (n_sampel, n_fitur).")
        if len(X) != len(y):
            raise ValueError("Jumlah baris X dan y berbeda.")
        if self.laplace_alpha < 0:
            raise ValueError("laplace_alpha tidak boleh negatif.")
        if self.prune and not 0 < self.confidence < 1:
            raise ValueError("confidence harus di antara 0 dan 1.")

        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self.n_features_ = X.shape[1]
        self.feature_types_ = self._resolve_feature_types()

        self.root_ = self._build(X, y_idx, np.ones(len(y_idx)), depth=0)
        if self.prune:
            from .c45_split import prune

            prune(self.root_, self.confidence)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = self._check_input(X)
        return np.array([self._distribution(self.root_, row) for row in X])

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def get_depth(self) -> int:
        self._check_fitted()
        return self._depth(self.root_)

    def get_n_leaves(self) -> int:
        self._check_fitted()
        return self._n_leaves(self.root_)

    def save(self, path: str) -> None:
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as file:
            pickle.dump(self, file)

    @classmethod
    def load(cls, path: str) -> "C45DecisionTree":
        with open(path, "rb") as file:
            model = pickle.load(file)
        if not isinstance(model, cls):
            raise TypeError(f"File {path} tidak berisi {cls.__name__}.")
        return model

    def _resolve_feature_types(self) -> list[str]:
        if self.feature_types is None:
            return ["numeric"] * self.n_features_
        feature_types = list(self.feature_types)
        if len(feature_types) != self.n_features_:
            raise ValueError(
                f"feature_types berisi {len(feature_types)} elemen, "
                f"padahal X punya {self.n_features_} fitur."
            )
        unknown = set(feature_types) - set(FEATURE_KINDS)
        if unknown:
            raise ValueError(f"Tipe fitur tidak dikenal: {sorted(unknown)}.")
        return feature_types

    def _build(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, depth: int) -> Node:
        class_weights = np.bincount(y, weights=w, minlength=self.n_classes_).astype(float)
        node = Node(class_weights=class_weights, depth=depth)

        if np.count_nonzero(class_weights > 0) <= 1:
            return node
        if self.max_depth is not None and depth >= self.max_depth:
            return node
        if class_weights.sum() < self.min_samples_split:
            return node

        split = self._choose_split(X, y, w)
        if split is None:
            return node

        from .c45_split import apply_split

        node.split = split
        for idx, child_weights in apply_split(X[:, split.feature], w, split):
            if child_weights.sum() <= 0:
                node.children.append(Node(class_weights=class_weights.copy(), depth=depth + 1))
            else:
                node.children.append(self._build(X[idx], y[idx], child_weights, depth + 1))
        return node

    def _choose_split(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> Split | None:
        candidates = []
        for feature, kind in enumerate(self.feature_types_):
            if kind == "categorical":
                split = best_categorical_split(
                    X[:, feature], y, w, self.n_classes_, self.min_samples_leaf
                )
            else:
                split = self._best_numeric_split(X[:, feature], y, w)
            if split is not None and split.gain > EPSILON:
                split.feature = feature
                candidates.append(split)

        if not candidates:
            return None
        average_gain = np.mean([split.gain for split in candidates])
        eligible = [split for split in candidates if split.gain >= average_gain - EPSILON]
        return max(eligible, key=lambda split: split.gain_ratio)

    def _best_numeric_split(self, x: np.ndarray, y: np.ndarray, w: np.ndarray) -> Split | None:
        from .c45_split import best_numeric_split

        return best_numeric_split(x, y, w, self.n_classes_, self.min_samples_leaf)

    def _leaf_proba(self, node: Node) -> np.ndarray:
        smoothed = node.class_weights + self.laplace_alpha
        return smoothed / smoothed.sum()

    def _distribution(self, node: Node, row: np.ndarray) -> np.ndarray:
        if node.is_leaf:
            return self._leaf_proba(node)
        branch = node.split.branch_of(row[node.split.feature])
        if branch is not None:
            return self._distribution(node.children[branch], row)
        return sum(
            fraction * self._distribution(child, row)
            for fraction, child in zip(node.split.branch_fractions, node.children)
        )

    def _check_fitted(self) -> None:
        if not hasattr(self, "root_"):
            raise RuntimeError("Model belum di-fit.")

    def _check_input(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError(
                f"X harus berbentuk (n_sampel, {self.n_features_})."
            )
        return X

    def _depth(self, node: Node) -> int:
        if node.is_leaf:
            return 0
        return 1 + max(self._depth(child) for child in node.children)

    def _n_leaves(self, node: Node) -> int:
        if node.is_leaf:
            return 1
        return sum(self._n_leaves(child) for child in node.children)
