"""Loading and schema handling for the xAPI-Edu-Data (Kaggle) dataset."""
from __future__ import annotations

import pandas as pd

RENAME = {
    "gender": "gender",
    "nationality": "nationality",
    "placeofbirth": "place_of_birth",
    "stageid": "stage",
    "gradeid": "grade",
    "sectionid": "section",
    "topic": "topic",
    "semester": "semester",
    "relation": "relation",
    "raisedhands": "raised_hands",
    "visitedresources": "visited_resources",
    "announcementsview": "announcements_view",
    "discussion": "discussion",
    "parentansweringsurvey": "parent_survey",
    "parentschoolsatisfaction": "parent_satisfaction",
    "studentabsencedays": "absence_days",
    "class": "performance",
}

# Behaviour = what the student does in the course (the signal a teacher can act on).
NUMERIC = ["raised_hands", "visited_resources", "announcements_view", "discussion"]
BEHAVIOUR_CAT = ["absence_days", "parent_survey", "parent_satisfaction"]
CONTEXT = ["stage", "grade", "section", "topic", "semester", "relation"]
DEMOGRAPHIC = ["gender", "nationality", "place_of_birth"]

FEATURE_SETS = {
    "behaviour": NUMERIC + BEHAVIOUR_CAT,
    "behaviour+context": NUMERIC + BEHAVIOUR_CAT + CONTEXT,
    "all": NUMERIC + BEHAVIOUR_CAT + CONTEXT + DEMOGRAPHIC,
}

LEVELS = ["L", "M", "H"]  # ordinal: Low < Medium < High
AT_RISK = "L"
# Features a teacher can plausibly influence (used for what-if suggestions).
ACTIONABLE = ["raised_hands", "visited_resources", "announcements_view", "discussion", "absence_days"]


def _key(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def normalise(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Rename columns to snake_case and validate. Target is optional for scoring new students."""
    df = df.rename(columns={c: RENAME[_key(c)] for c in df.columns if _key(c) in RENAME})
    need = FEATURE_SETS["all"] + (["performance"] if require_target else [])
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing expected columns: {missing}")
    keep = FEATURE_SETS["all"] + (["performance"] if "performance" in df.columns else [])
    df = df[keep].copy()
    if "performance" in df.columns:
        bad = set(df["performance"].dropna().unique()) - set(LEVELS)
        if bad:
            raise ValueError(f"Unexpected values in Class column: {sorted(bad)}")
        if require_target:
            df = df.dropna(subset=["performance"])
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.reset_index(drop=True)


def load(path: str) -> pd.DataFrame:
    """Read the xAPI-Edu-Data CSV with the target column."""
    return normalise(pd.read_csv(path), require_target=True)


def split_xy(df: pd.DataFrame, feature_set: str):
    cols = FEATURE_SETS[feature_set]
    return df[cols], df["performance"]


def ordinal(y) -> "pd.Series":
    return pd.Series(y).map({l: i for i, l in enumerate(LEVELS)})


CHOICES = {
    "absence_days": ["Under-7", "Above-7"],
    "parent_survey": ["Yes", "No"],
    "parent_satisfaction": ["Good", "Bad"],
    "relation": ["Father", "Mum"],
    "stage": ["lowerlevel", "MiddleSchool", "HighSchool"],
    "grade": [f"G-{i:02d}" for i in range(2, 13)],
    "section": ["A", "B", "C"],
    "semester": ["F", "S"],
    "topic": ["IT", "Math", "Arabic", "Biology", "Science", "English", "Quran", "Spanish", "French",
              "History", "Chemistry", "Geology", "Physics"],
}
