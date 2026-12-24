import pytest
from fastapi.testclient import TestClient

from edm import api
from edm.advice import best_change_batch, what_if
from edm.data import split_xy
from edm.modeling import build_pipeline
from edm.synthetic import make_synthetic
from edm.train import run

STUDENT = {"raised_hands": 10, "visited_resources": 10, "announcements_view": 10, "discussion": 10,
           "absence_days": "Above-7", "parent_survey": "No", "parent_satisfaction": "Bad", "relation": "Father",
           "stage": "HighSchool", "grade": "G-09", "section": "A", "topic": "IT", "semester": "F"}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    d = tmp_path_factory.mktemp("art")
    run(make_synthetic(300, 2), d / "rep", d / "mod", n_splits=5, n_repeats=1, models=["majority", "logistic"], quiet=True)
    api.MODEL_PATH, api.REPORT_PATH = d / "mod" / "model.joblib", d / "rep" / "results.json"
    api.bundle.cache_clear()
    return TestClient(api.app)


def test_meta_lists_fields(client):
    m = client.get("/api/meta").json()
    names = {f["name"] for f in m["fields"]}
    assert {"raised_hands", "absence_days", "topic"} <= names and 0 < m["threshold"] < 1


def test_predict_flags_disengaged_student_and_explains(client):
    r = client.post("/api/predict", json={"student": STUDENT}).json()
    assert r["flagged"] is True and 0 <= r["risk"] <= 1
    assert r["what_if"] and r["what_if"][0]["risk_drop"] >= r["what_if"][-1]["risk_drop"]


def test_predict_rejects_bad_input(client):
    assert client.post("/api/predict", json={"student": {**STUDENT, "raised_hands": 150}}).status_code == 422
    assert client.post("/api/predict", json={"student": {**STUDENT, "topic": "Nope"}}).status_code == 422
    bad = {k: v for k, v in STUDENT.items() if k != "discussion"}
    assert client.post("/api/predict", json={"student": bad}).status_code == 422


def test_cohort_sample_sorted_by_risk(client):
    r = client.post("/api/cohort", json={"sample": True}).json()
    risks = [s["risk"] for s in r["students"]]
    assert r["sample"] and risks == sorted(risks, reverse=True) and r["total"] == 60
    assert r["flagged"] == sum(s["flagged"] for s in r["students"])


def test_cohort_csv_and_errors(client):
    csv = make_synthetic(20, 3).to_csv(index=False)
    r = client.post("/api/cohort", json={"csv": csv}).json()
    assert r["total"] == 20 and r["students"][0]["actual"] in {"L", "M", "H"}
    assert client.post("/api/cohort", json={"csv": "a,b\n1,2"}).status_code == 422
    assert client.post("/api/cohort", json={}).status_code == 422


def test_report_endpoint(client):
    assert client.get("/api/report").json()["best_model"] == "logistic"


def test_best_change_batch_matches_single_what_if():
    df = make_synthetic(200, 4)
    X, y = split_xy(df, "behaviour+context")
    m = build_pipeline("logistic").fit(X, y)
    batch = best_change_batch(m, X.head(15))
    for i in range(15):
        single = what_if(m, X.iloc[i].to_dict())
        top = single.risk_drop.max() if not single.empty else 0.0
        assert batch.risk_drop.iloc[i] == pytest.approx(max(top, 0.0), abs=1e-9)
