"""Model zoo and preprocessing. Every pipeline takes the RAW dataframe."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import FEATURE_SETS, NUMERIC

MODELS = ["majority", "logistic", "naive_bayes", "random_forest", "grad_boosting"]


def _estimator(name: str, seed: int):
    if name == "majority":
        return DummyClassifier(strategy="prior")
    if name == "logistic":
        return LogisticRegression(max_iter=2000, C=1.0)
    if name == "naive_bayes":
        return GaussianNB()
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=1)
    if name == "grad_boosting":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=seed)
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")


def build_pipeline(model: str, feature_set: str = "behaviour+context", seed: int = 0) -> Pipeline:
    cols = FEATURE_SETS[feature_set]
    num = [c for c in cols if c in NUMERIC]
    cat = [c for c in cols if c not in NUMERIC]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])
    return Pipeline([("pre", pre), ("clf", _estimator(model, seed))])
