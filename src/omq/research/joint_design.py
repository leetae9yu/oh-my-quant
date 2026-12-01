"""Train-only centering, interaction construction, and ridge logistic fitting."""

from dataclasses import dataclass
from typing import override

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True, slots=True)
class JointCrashContractError(ValueError):
    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


def _products(main: npt.NDArray[np.float64], pairs: tuple[tuple[int, int], ...]) -> npt.NDArray[np.float64]:
    return np.column_stack([main[:, left] * main[:, right] for left, right in pairs])


@dataclass(frozen=True, slots=True)
class RidgeFit:
    main_columns: tuple[str, ...]
    pairs: tuple[tuple[int, int], ...]
    scaler: StandardScaler
    interaction_scaler: StandardScaler | None
    model: LogisticRegression

    def predict(self, features: pd.DataFrame) -> npt.NDArray[np.float64]:
        main = np.asarray(
            self.scaler.transform(features.loc[:, list(self.main_columns)].to_numpy(dtype=float)),
            dtype=np.float64,
        )
        design = main
        if self.interaction_scaler is not None:
            design = np.column_stack((main, self.interaction_scaler.transform(_products(main, self.pairs))))
        return self.model.predict_proba(design)[:, 1]


def fit_ridge(features: pd.DataFrame, event: pd.Series, c_value: float) -> RidgeFit:
    """Standardize main effects before their products; fit both scalers on training only."""
    main_columns = tuple(str(c) for c in features.columns if "*" not in str(c))
    pair_names = [str(c).split("*") for c in features.columns if "*" in str(c)]
    pairs = tuple((main_columns.index(left), main_columns.index(right)) for left, right in pair_names)
    raw = features.loc[:, list(main_columns)].to_numpy(dtype=float)
    labels = event.to_numpy(dtype=np.int64)
    if len(np.unique(labels)) != 2:
        raise JointCrashContractError("Ridge logistic training requires both event classes")
    scaler = StandardScaler().fit(raw)
    main = np.asarray(scaler.transform(raw), dtype=np.float64)
    interaction_scaler = None
    design = main
    if pairs:
        products = _products(main, pairs)
        interaction_scaler = StandardScaler().fit(products)
        design = np.column_stack((main, interaction_scaler.transform(products)))
    model = LogisticRegression(C=c_value, solver="lbfgs", max_iter=2000)
    model.fit(design, labels)
    return RidgeFit(main_columns, pairs, scaler, interaction_scaler, model)
