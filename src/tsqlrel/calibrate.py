"""Lightweight reliability predictors and database-disjoint evaluation protocols.

Predictors map gold-free features -> P(answer is correct).
Protocols (all use GroupKFold over db_id, so test databases are never seen during fitting):
  clean_fit : fit on CLEAN rows of training databases, predict every family on held-out databases
  family_fit: fit on the SAME family on training databases (reference / upper bound)
  mixed_loo : fit on clean + all OTHER families on training databases, predict the held-out family
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def make_model(kind: str, seed: int = 0):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=seed))
    if kind == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=seed, n_jobs=-1)
    raise ValueError(kind)


class Reliability:
    """Predictor with optional isotonic post-calibration (fit on a held-out slice of the training data)."""

    def __init__(self, kind: str = "logreg", features: list[str] | None = None, isotonic: bool = False, seed: int = 0):
        self.kind, self.features, self.isotonic, self.seed = kind, features, isotonic, seed
        self.model = None
        self.iso = None
        self.constant: float | None = None

    def fit(self, df: pd.DataFrame, y: np.ndarray, groups: np.ndarray | None = None):
        X = df[self.features].to_numpy(float)
        y = np.asarray(y).astype(int)
        if len(np.unique(y)) < 2:
            self.constant = float(y.mean()) if len(y) else 0.5
            return self
        if self.isotonic and groups is not None and len(np.unique(groups)) >= 4:
            tr, ca = next(iter(GroupKFold(n_splits=4).split(X, y, groups)))
            self.model = make_model(self.kind, self.seed).fit(X[tr], y[tr])
            if len(np.unique(y[ca])) > 1:
                self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(
                    self.model.predict_proba(X[ca])[:, 1], y[ca])
        else:
            self.model = make_model(self.kind, self.seed).fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.constant is not None:
            return np.full(len(df), self.constant)
        p = self.model.predict_proba(df[self.features].to_numpy(float))[:, 1]
        if self.iso is not None:
            p = self.iso.predict(p)
        return np.clip(p, 1e-4, 1 - 1e-4)


def oof_predictions(df: pd.DataFrame, features: list[str], protocol: str, kind: str = "logreg",
                    n_splits: int = 5, seed: int = 0, isotonic: bool = False) -> np.ndarray:
    """Out-of-fold, database-disjoint predictions for every row of ``df`` under ``protocol``.
    ``df`` needs columns: db_id, family, label (1=correct)."""
    pred = np.full(len(df), np.nan)
    dbs = df["db_id"].to_numpy()
    n_groups = len(np.unique(dbs))
    k = max(2, min(n_splits, n_groups))
    gkf = GroupKFold(n_splits=k)
    fam = df["family"].to_numpy()
    y = df["label"].to_numpy()
    for tr_idx, te_idx in gkf.split(df, y, dbs):
        for f in np.unique(fam[te_idx]):
            te = te_idx[fam[te_idx] == f]
            if protocol == "clean_fit":
                tr = tr_idx[fam[tr_idx] == "clean"]
            elif protocol == "family_fit":
                tr = tr_idx[fam[tr_idx] == f]
            elif protocol == "mixed_loo":
                tr = tr_idx[(fam[tr_idx] == "clean") | (fam[tr_idx] != f)]
            else:
                raise ValueError(protocol)
            if len(tr) == 0:
                continue
            m = Reliability(kind, features, isotonic, seed).fit(df.iloc[tr], y[tr], dbs[tr])
            pred[te] = m.predict(df.iloc[te])
    return pred
