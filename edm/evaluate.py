"""Evaluation: repeated stratified CV, corrected paired test, importance, fairness, threshold."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold

from .data import AT_RISK, LEVELS, ordinal


def fold_metrics(y_true, y_pred) -> dict:
    risk_true = (np.asarray(y_true) == AT_RISK)
    risk_pred = (np.asarray(y_pred) == AT_RISK)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=LEVELS, zero_division=0),
        "qwk": cohen_kappa_score(ordinal(y_true), ordinal(y_pred), weights="quadratic"),
        "risk_recall": recall_score(risk_true, risk_pred, zero_division=0),
        "risk_precision": precision_score(risk_true, risk_pred, zero_division=0),
    }


def cross_evaluate(pipe, X, y, n_splits=10, n_repeats=3, seed=0, with_importance=False):
    """Repeated stratified k-fold. Preprocessing is fitted inside each training fold.

    Returns (per-fold metrics DataFrame, out-of-fold P(at-risk) averaged over repeats,
    mean permutation importance or None).
    """
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows, imps = [], []
    oof_sum = np.zeros(len(y))
    oof_cnt = np.zeros(len(y))
    for i, (tr, te) in enumerate(cv.split(X, y)):
        m = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        pred = m.predict(X.iloc[te])
        rows.append({"repeat": i // n_splits, "fold": i % n_splits, **fold_metrics(y.iloc[te], pred)})
        j = list(m.classes_).index(AT_RISK)
        oof_sum[te] += m.predict_proba(X.iloc[te])[:, j]
        oof_cnt[te] += 1
        if with_importance:
            r = permutation_importance(m, X.iloc[te], y.iloc[te], scoring="f1_macro",
                                       n_repeats=5, random_state=seed)
            imps.append(r.importances_mean)
    imp = None
    if with_importance:
        imp = pd.Series(np.mean(imps, axis=0), index=X.columns).sort_values(ascending=False)
    return pd.DataFrame(rows), oof_sum / oof_cnt, imp


def summarise(folds: pd.DataFrame) -> pd.Series:
    out = {}
    for c in ["accuracy", "macro_f1", "qwk", "risk_recall", "risk_precision"]:
        out[c] = folds[c].mean()
        out[c + "_std"] = folds[c].std()
    return pd.Series(out)


def corrected_paired_ttest(a: np.ndarray, b: np.ndarray, n_train: int, n_test: int) -> tuple[float, float]:
    """Nadeau & Bengio (2003) corrected resampled t-test.

    Plain paired t-tests on CV folds are over-confident because folds share training
    data. The correction inflates the variance by (1/k + n_test/n_train).
    """
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return float(t), float(p)


def pick_threshold(p_risk: np.ndarray, is_risk: np.ndarray, target_recall: float = 0.85) -> dict:
    """Highest P(at-risk) cut-off that still catches `target_recall` of truly at-risk students."""
    p_risk, is_risk = np.asarray(p_risk), np.asarray(is_risk, dtype=bool)
    best = {"threshold": 0.0, "recall": 1.0, "precision": float(is_risk.mean()), "flag_rate": 1.0}
    for t in np.unique(np.round(p_risk, 4))[::-1]:
        flag = p_risk >= t
        rec = (flag & is_risk).sum() / max(is_risk.sum(), 1)
        if rec >= target_recall:
            prec = (flag & is_risk).sum() / max(flag.sum(), 1)
            return {"threshold": float(t), "recall": float(rec), "precision": float(prec),
                    "flag_rate": float(flag.mean())}
    return best


def fairness_table(df: pd.DataFrame, p_risk: np.ndarray, threshold: float, groups=("gender", "nationality"),
                   min_n: int = 20) -> pd.DataFrame:
    """Per-group at-risk recall and false-alarm rate at the chosen threshold."""
    flag = np.asarray(p_risk) >= threshold
    truth = (df["performance"] == AT_RISK).to_numpy()
    rows = []
    for g in groups:
        for val, idx in df.groupby(g).groups.items():
            ix = df.index.get_indexer(idx)
            if len(ix) < min_n:
                continue
            pos, neg = truth[ix].sum(), (~truth[ix]).sum()
            rows.append({
                "attribute": g, "group": val, "n": len(ix), "at_risk_n": int(pos),
                "recall": (flag[ix] & truth[ix]).sum() / pos if pos else np.nan,
                "false_alarm_rate": (flag[ix] & ~truth[ix]).sum() / neg if neg else np.nan,
                "flag_rate": flag[ix].mean(),
            })
    return pd.DataFrame(rows)
