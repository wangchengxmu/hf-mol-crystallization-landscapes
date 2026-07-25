from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


FRACTIONS = [
    "water_fraction",
    "hf_fraction",
    "linker_fraction",
    "formic_acid_fraction",
    "tea_fraction",
]
CV_SEEDS = [11, 29, 47, 71, 101]


@dataclass(frozen=True)
class BBCValidation:
    balanced_accuracy_mean: float
    balanced_accuracy_sd: float
    roc_auc_mean: float
    roc_auc_sd: float
    scored_folds: int


def composition_groups(frame: pd.DataFrame) -> np.ndarray:
    rounded = frame[FRACTIONS].round(6)
    return pd.factorize(pd.MultiIndex.from_frame(rounded))[0]


def target_lattice_labels(frame: pd.DataFrame) -> np.ndarray:
    values = frame["target_lattice_present"]
    if values.dtype == bool:
        return values.to_numpy(int)
    return values.astype(str).str.lower().eq("true").to_numpy(int)


def bbc_estimator(probability: bool) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                SVC(
                    C=3.0,
                    gamma=0.1,
                    kernel="rbf",
                    class_weight="balanced",
                    probability=probability,
                    random_state=42,
                ),
            ),
        ]
    )


def validate_bbc_field(frame: pd.DataFrame) -> BBCValidation:
    features = frame[["hf_fraction", "linker_fraction"]].astype(float)
    labels = target_lattice_labels(frame)
    groups = composition_groups(frame)
    balanced_scores: list[float] = []
    auc_scores: list[float] = []
    for seed in CV_SEEDS:
        splitter = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=seed,
        )
        for train, test in splitter.split(features, labels, groups):
            estimator = bbc_estimator(probability=False)
            estimator.fit(features.iloc[train], labels[train])
            balanced_scores.append(
                balanced_accuracy_score(
                    labels[test],
                    estimator.predict(features.iloc[test]),
                )
            )
            auc_scores.append(
                roc_auc_score(
                    labels[test],
                    estimator.decision_function(features.iloc[test]),
                )
            )
    balanced = np.asarray(balanced_scores)
    auc = np.asarray(auc_scores)
    return BBCValidation(
        balanced_accuracy_mean=float(np.mean(balanced)),
        balanced_accuracy_sd=float(np.std(balanced, ddof=1)),
        roc_auc_mean=float(np.mean(auc)),
        roc_auc_sd=float(np.std(auc, ddof=1)),
        scored_folds=len(balanced),
    )


def fitted_bbc_field(
    frame: pd.DataFrame,
    resolution: int = 280,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = frame[["hf_fraction", "linker_fraction"]].astype(float)
    labels = target_lattice_labels(frame)
    estimator = bbc_estimator(probability=True)
    estimator.fit(features, labels)

    x = features["hf_fraction"].to_numpy(float)
    y = features["linker_fraction"].to_numpy(float)
    x_pad = max(0.015, 0.04 * (x.max() - x.min()))
    y_pad = max(0.015, 0.04 * (y.max() - y.min()))
    xx, yy = np.meshgrid(
        np.linspace(max(0, x.min() - x_pad), min(1, x.max() + x_pad), resolution),
        np.linspace(max(0, y.min() - y_pad), min(1, y.max() + y_pad), resolution),
    )
    query = np.column_stack([xx.ravel(), yy.ravel()])
    hull = ConvexHull(features.to_numpy(float))
    supported = np.all(
        query @ hull.equations[:, :-1].T + hull.equations[:, -1] <= 1e-12,
        axis=1,
    )
    probability = estimator.predict_proba(
        pd.DataFrame(query, columns=["hf_fraction", "linker_fraction"])
    )[:, 1]
    probability[~supported] = np.nan
    return xx, yy, probability.reshape(xx.shape)
