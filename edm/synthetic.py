"""Synthetic stand-in with the same schema as xAPI-Edu-Data.

ONLY for tests and for trying the app without the real file. It is not the real
dataset and nothing computed on it should be reported as a result.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic(n: int = 480, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    engagement = rng.normal(0, 1, n)
    absent_high = (rng.random(n) < 1 / (1 + np.exp(1.2 * engagement + 0.2)))
    score = engagement - 0.9 * absent_high + rng.normal(0, 0.6, n)
    q = np.quantile(score, [0.27, 0.65])
    perf = np.where(score < q[0], "L", np.where(score < q[1], "M", "H"))

    def count(scale):
        return np.clip(((engagement * scale + rng.normal(0, 0.8 * scale, n)) * 18 + 50), 0, 100).round()

    return pd.DataFrame({
        "gender": rng.choice(["M", "F"], n, p=[0.64, 0.36]),
        "nationality": rng.choice(["KW", "Jordan", "Iraq", "Palestine", "Other"], n, p=[0.4, 0.37, 0.08, 0.08, 0.07]),
        "place_of_birth": rng.choice(["KuwaIT", "Jordan", "Iraq", "Other"], n, p=[0.4, 0.38, 0.1, 0.12]),
        "stage": rng.choice(["lowerlevel", "MiddleSchool", "HighSchool"], n),
        "grade": rng.choice([f"G-{i:02d}" for i in range(2, 13)], n),
        "section": rng.choice(["A", "B", "C"], n),
        "topic": rng.choice(["IT", "Math", "Arabic", "Science", "English", "Quran"], n),
        "semester": rng.choice(["F", "S"], n),
        "relation": rng.choice(["Father", "Mum"], n),
        "raised_hands": count(1.0),
        "visited_resources": count(1.1),
        "announcements_view": count(0.8),
        "discussion": count(0.6),
        "parent_survey": rng.choice(["Yes", "No"], n),
        "parent_satisfaction": rng.choice(["Good", "Bad"], n),
        "absence_days": np.where(absent_high, "Above-7", "Under-7"),
        "performance": perf,
    })
