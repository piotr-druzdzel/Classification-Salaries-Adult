"""Small, tested building blocks for judging a probabilistic classifier.

Three questions come up with every imbalanced yes/no prediction, and each has a helper:
where to put the threshold, whether the probabilities mean what they say, and whether the
errors fall evenly on different groups of people.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from statistics import NormalDist

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import precision_recall_curve


def best_threshold(y_true: ArrayLike, scores: ArrayLike) -> tuple[float, float]:
    """The score threshold with the highest F1, and that F1.

    Predicting "yes" when ``score >= threshold``. Choose it on data the test set has never
    seen, e.g. out-of-fold predictions on the training set.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    # The last precision/recall pair belongs to no threshold (nothing predicted positive).
    precision, recall = precision[:-1], recall[:-1]
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Confidence interval of a proportion (Wilson score).

    Unlike "p ± 1.96·sqrt(p(1-p)/n)" it stays inside [0, 1] and stays honest for small
    groups, which is where error rates by group are most uncertain.
    """
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("need 0 <= successes <= trials and trials > 0")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = successes / trials
    centre = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    half = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / (1 + z * z / trials)
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def _rate(successes: int, trials: int) -> tuple[float, float, float]:
    if trials == 0:
        return np.nan, np.nan, np.nan
    low, high = wilson_interval(successes, trials)
    return successes / trials, low, high


def rates_by_group(y_true: pd.Series, y_pred: pd.Series, groups: pd.Series) -> pd.DataFrame:
    """Per group: size, actual and predicted positives, and the error rates.

    - ``n``, ``positives``, ``flagged``: people in the group, actual positives among them,
      and how many the model predicts positive.
    - ``base_rate``: share of the group that is actually positive.
    - ``selection_rate``: share of the group the model predicts positive.
    - ``tpr``: true positive rate (recall), the share of actual positives the model finds.
    - ``fpr``: false positive rate, the share of actual negatives it wrongly flags.
    - ``precision``: the share of its positive predictions that are right.

    The three rates come with the bounds of their 95% Wilson interval (``*_low``,
    ``*_high``). The groups are sorted from the largest to the smallest.
    """
    if not len(y_true) == len(y_pred) == len(groups):
        raise ValueError("y_true, y_pred and groups must have the same length")
    truth = np.asarray(y_true, dtype=bool)
    predicted = np.asarray(y_pred, dtype=bool)
    labels = np.asarray(groups)
    rows = {}
    for group in pd.unique(labels):
        member = labels == group
        actual, flagged = truth[member], predicted[member]
        n, positives = int(member.sum()), int(actual.sum())
        row: dict[str, float] = {
            "n": n,
            "positives": positives,
            "flagged": int(flagged.sum()),
            "base_rate": positives / n,
            "selection_rate": flagged.mean(),
        }
        for name, successes, trials in [
            ("tpr", int((flagged & actual).sum()), positives),
            ("fpr", int((flagged & ~actual).sum()), n - positives),
            ("precision", int((flagged & actual).sum()), int(flagged.sum())),
        ]:
            row[name], row[f"{name}_low"], row[f"{name}_high"] = _rate(successes, trials)
        rows[group] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    counts = ["n", "positives", "flagged"]
    table[counts] = table[counts].astype(int)
    return table.sort_values("n", ascending=False)


def joint_permutation_drop(
    score: Callable[[pd.DataFrame], float],
    X: pd.DataFrame,
    columns: Sequence[str],
    n_repeats: int = 10,
    random_state: int = 0,
) -> np.ndarray:
    """How much ``score`` drops when ``columns`` are shuffled together, once per repeat.

    The rows of all the named columns are permuted with one and the same permutation, so
    the columns keep their relation to each other and lose only their relation to the rest.
    Shuffling two related columns one at a time understates both: the model can read from
    the one what was taken from the other.
    """
    missing = [column for column in columns if column not in X.columns]
    if missing:
        raise KeyError(f"unknown columns: {missing}")
    if n_repeats < 1:
        raise ValueError("n_repeats must be at least 1")
    rng = np.random.default_rng(random_state)
    reference = score(X)
    drops = []
    for _ in range(n_repeats):
        shuffled = X.copy()
        order = rng.permutation(len(X))
        shuffled[list(columns)] = X[list(columns)].iloc[order].to_numpy()
        drops.append(reference - score(shuffled))
    return np.asarray(drops)


def reliability(y_true: ArrayLike, proba: ArrayLike, n_bins: int = 10) -> pd.DataFrame:
    """Predicted against observed frequency in bins of equal size (by predicted probability).

    A calibrated model has ``observed`` close to ``predicted`` in every bin.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    frame = pd.DataFrame(
        {"y": np.asarray(y_true, dtype=float), "p": np.asarray(proba, dtype=float)}
    )
    order = frame["p"].rank(method="first")
    frame["bin"] = pd.qcut(order, q=min(n_bins, len(frame)), labels=False)
    table = frame.groupby("bin").agg(
        predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")
    )
    return table.reset_index(drop=True)


def expected_calibration_error(y_true: ArrayLike, proba: ArrayLike, n_bins: int = 10) -> float:
    """Average gap between predicted and observed frequency, weighted by the size of each bin."""
    table = reliability(y_true, proba, n_bins)
    gaps = (table["observed"] - table["predicted"]).abs()
    return float((gaps * table["n"]).sum() / table["n"].sum())
