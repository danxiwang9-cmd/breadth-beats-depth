"""Adaptive retrieval-depth policy: predict, per query, how deep the first-stage
retriever should go so that a downstream evidence budget is not wasted.

The supervision target is the *knee* of the recall--depth curve:

    k*(q) = min { k : Recall@k(q) >= (1 - rho) * Recall@K(q) }

i.e. the shallowest depth that already attains (1 - rho) of the recall available
at the maximum depth K.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def knee_target(recalls: np.ndarray, depths: np.ndarray, rho: float = 0.05) -> int:
    r_max = recalls[-1]
    if r_max <= 0:
        return int(depths[0])
    need = (1.0 - rho) * r_max
    ok = np.where(recalls >= need - 1e-12)[0]
    return int(depths[ok[0]]) if ok.size else int(depths[-1])


def make_model(kind: str = "hgb"):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if kind == "hgb":
        return HistGradientBoostingRegressor(
            max_depth=3, max_iter=120, learning_rate=0.08, min_samples_leaf=20, l2_regularization=1.0
        )
    raise ValueError(kind)


def fit_predict_cv(feats: np.ndarray, targets: np.ndarray, kind: str = "hgb",
                   n_splits: int = 5, seed: int = 0, lo: float = 5.0, hi: float = 100.0) -> np.ndarray:
    """Cross-fitted predictions: every query is predicted by a model that never
    saw it during training."""
    preds = np.zeros(len(targets))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in kf.split(feats):
        model = make_model(kind)
        model.fit(feats[tr], np.log1p(targets[tr]))
        preds[te] = np.expm1(model.predict(feats[te]))
    return np.clip(np.round(preds), lo, hi)


def sigma_max_policy(feats: np.ndarray, c: float = 12.0, lo: float = 5.0, hi: float = 100.0) -> np.ndarray:
    """Score-distribution heuristic baseline: sharper score peaks -> shallower depth."""
    sigma = feats[:, 0]
    k = c / (sigma + 1e-6)
    return np.clip(np.round(k), lo, hi)