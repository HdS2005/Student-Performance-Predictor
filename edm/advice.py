"""What-if analysis: which behaviour changes move a student's predicted risk the most?

IMPORTANT: this is associational, not causal. The model says "students who look like this
but with more resource visits are usually less at risk", not "forcing more visits will help".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import ACTIONABLE, AT_RISK, NUMERIC


def risk_of(model, row: pd.DataFrame) -> float:
    j = list(model.classes_).index(AT_RISK)
    return float(model.predict_proba(row)[0, j])


def what_if(model, student: dict, features=ACTIONABLE, step: int = 15) -> pd.DataFrame:
    base_row = pd.DataFrame([student])
    base = risk_of(model, base_row)
    out = []
    for f in features:
        if f not in base_row.columns:
            continue
        if f in NUMERIC:
            new_val = min(100, float(student[f]) + step)
            if new_val == student[f]:
                continue
            label = f"{f} +{int(new_val - student[f])}"
        elif f == "absence_days" and student[f] == "Above-7":
            new_val, label = "Under-7", "absence_days: Above-7 -> Under-7"
        else:
            continue
        alt = base_row.copy()
        alt[f] = new_val
        out.append({"change": label, "risk_before": base, "risk_after": risk_of(model, alt)})
    res = pd.DataFrame(out, columns=["change", "risk_before", "risk_after"])
    if not res.empty:
        res["risk_drop"] = res["risk_before"] - res["risk_after"]
        res = res.sort_values("risk_drop", ascending=False).reset_index(drop=True)
    return res


_SHORT = {"raised_hands": "Raise hands more often", "visited_resources": "Visit course resources more",
          "announcements_view": "Read announcements", "discussion": "Join discussions"}


def best_change_batch(model, X: pd.DataFrame, step: int = 15) -> pd.DataFrame:
    """For every student, the single behaviour change with the largest predicted risk drop.

    One predict_proba call per feature over the whole cohort, so it stays fast for a full class.
    """
    j = list(model.classes_).index(AT_RISK)
    base = model.predict_proba(X)[:, j]
    best_drop = np.zeros(len(X))
    best_label = np.array([""] * len(X), dtype=object)
    for f in ACTIONABLE:
        if f not in X.columns:
            continue
        alt = X.copy()
        if f in NUMERIC:
            alt[f] = (alt[f] + step).clip(upper=100)
            label = f"{_SHORT[f]} (+{step})"
            applicable = (X[f] < 100).to_numpy()
        else:
            alt[f] = "Under-7"
            label = "Cut absences to under 7 days"
            applicable = (X[f] == "Above-7").to_numpy()
        drop = base - model.predict_proba(alt)[:, j]
        better = applicable & (drop > best_drop)
        best_drop = np.where(better, drop, best_drop)
        best_label = np.where(better, label, best_label)
    return pd.DataFrame({"risk": base, "suggestion": best_label, "risk_drop": best_drop}, index=X.index)
