import numpy as np
import pandas as pd
import pytest

from edm.advice import risk_of, what_if
from edm.data import FEATURE_SETS, load, normalise, split_xy
from edm.evaluate import corrected_paired_ttest, cross_evaluate, fairness_table, pick_threshold
from edm.modeling import MODELS, build_pipeline
from edm.synthetic import make_synthetic
from edm.train import run


@pytest.fixture(scope="module")
def df():
    return make_synthetic(300, seed=1)


def kaggle_style(df):
    """Rename to the original Kaggle headers to test the loader."""
    inv = {"place_of_birth": "PlaceofBirth", "nationality": "NationalITy", "stage": "StageID", "grade": "GradeID",
           "section": "SectionID", "raised_hands": "raisedhands", "visited_resources": "VisITedResources",
           "announcements_view": "AnnouncementsView", "parent_survey": "ParentAnsweringSurvey",
           "parent_satisfaction": "ParentschoolSatisfaction", "absence_days": "StudentAbsenceDays",
           "performance": "Class", "topic": "Topic", "semester": "Semester", "relation": "Relation",
           "discussion": "Discussion"}
    return df.rename(columns=inv)


def test_loader_accepts_kaggle_headers(tmp_path, df):
    p = tmp_path / "d.csv"
    kaggle_style(df).to_csv(p, index=False)
    out = load(str(p))
    assert set(FEATURE_SETS["all"] + ["performance"]) <= set(out.columns) and len(out) == len(df)


def test_loader_rejects_missing_and_bad_target(df):
    with pytest.raises(ValueError, match="missing"):
        normalise(df.drop(columns=["discussion"]))
    bad = df.copy(); bad.loc[0, "performance"] = "Z"
    with pytest.raises(ValueError, match="Class"):
        normalise(bad)


def test_target_optional_for_scoring(df):
    assert "performance" not in normalise(df.drop(columns=["performance"]), require_target=False).columns


@pytest.mark.parametrize("m", MODELS)
def test_every_model_fits_and_predicts(df, m):
    X, y = split_xy(df, "behaviour+context")
    pipe = build_pipeline(m).fit(X, y)
    assert set(pipe.predict(X)) <= {"L", "M", "H"}


def test_missing_values_are_imputed_inside_pipeline(df):
    X, y = split_xy(df, "behaviour+context")
    X = X.copy(); X.loc[:20, "raised_hands"] = np.nan; X.loc[:10, "topic"] = np.nan
    build_pipeline("logistic").fit(X, y).predict(X)


def test_model_beats_majority_on_signal_data(df):
    X, y = split_xy(df, "behaviour")
    base, _, _ = cross_evaluate(build_pipeline("majority", "behaviour"), X, y, 5, 1)
    lr, _, _ = cross_evaluate(build_pipeline("logistic", "behaviour"), X, y, 5, 1)
    assert lr["accuracy"].mean() > base["accuracy"].mean() + 0.1


def test_cv_is_reproducible_and_importance_covers_all_features(df):
    X, y = split_xy(df, "behaviour")
    a, _, imp = cross_evaluate(build_pipeline("logistic", "behaviour"), X, y, 5, 1, seed=3, with_importance=True)
    b, _, _ = cross_evaluate(build_pipeline("logistic", "behaviour"), X, y, 5, 1, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert set(imp.index) == set(X.columns)


def test_corrected_ttest_is_more_conservative_than_plain():
    rng = np.random.default_rng(0)
    a = rng.normal(0.02, 0.03, 30); b = np.zeros(30)
    from scipy import stats
    _, p_plain = stats.ttest_rel(a, b)
    _, p_corr = corrected_paired_ttest(a, b, 270, 30)
    assert p_corr > p_plain
    assert corrected_paired_ttest(b, b, 270, 30) == (0.0, 1.0)


def test_threshold_meets_target_recall():
    rng = np.random.default_rng(0)
    truth = rng.random(500) < 0.3
    p = np.clip(truth * 0.35 + rng.random(500) * 0.65, 0, 1)
    t = pick_threshold(p, truth, 0.85)
    assert t["recall"] >= 0.85 and 0 < t["flag_rate"] <= 1
    assert ((p >= t["threshold"]) & truth).sum() / truth.sum() >= 0.85


def test_fairness_table_groups(df):
    p = np.random.default_rng(0).random(len(df))
    f = fairness_table(df, p, 0.5, min_n=10)
    assert {"gender", "nationality"} <= set(f.attribute) and f.n.min() >= 10
    assert f.recall.between(0, 1).all()


def test_what_if_ranks_absence_fix_for_absent_student(df):
    X, y = split_xy(df, "behaviour+context")
    m = build_pipeline("logistic").fit(X, y)
    student = X[X.absence_days == "Above-7"].iloc[0].to_dict()
    res = what_if(m, student)
    assert "absence_days: Above-7 -> Under-7" in set(res.change)
    assert res.risk_drop.is_monotonic_decreasing
    assert res.set_index("change").loc["absence_days: Above-7 -> Under-7", "risk_drop"] > 0


def test_what_if_skips_capped_features(df):
    X, y = split_xy(df, "behaviour+context")
    m = build_pipeline("logistic").fit(X, y)
    s = X.iloc[0].to_dict(); s.update(raised_hands=100, absence_days="Under-7")
    assert not any(c.startswith("raised_hands") for c in what_if(m, s).change)


def test_end_to_end_writes_artifacts(tmp_path, df):
    r = run(df, tmp_path / "rep", tmp_path / "mod", n_splits=5, n_repeats=1, models=["majority", "logistic"], quiet=True)
    assert r["best_model"] == "logistic"
    for f in ["results.md", "results.json", "model_comparison.png", "feature_importance.png"]:
        assert (tmp_path / "rep" / f).exists()
    import joblib
    b = joblib.load(tmp_path / "mod" / "model.joblib")
    assert 0 <= risk_of(b["model"], df[b["meta"]["features"]].head(1)) <= 1
