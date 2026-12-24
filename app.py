"""EduRisk dashboard.  Run:  streamlit run app.py"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from edm.advice import risk_of, what_if
from edm.data import ACTIONABLE, NUMERIC, normalise

st.set_page_config(page_title="EduRisk", layout="wide")
MODEL_PATH, REPORT = Path("models/model.joblib"), Path("reports/results.md")

st.title("EduRisk: early-warning for at-risk students")
if not MODEL_PATH.exists():
    st.error("No trained model found. Run `python -m edm.train --data data/xAPI-Edu-Data.csv` first.")
    st.stop()
bundle = joblib.load(MODEL_PATH)
model, meta = bundle["model"], bundle["meta"]
thr = meta["threshold"]
st.caption(f"Model: {meta['model']} · trained on {meta['n_train']} students · flag when P(at-risk) ≥ {thr:.2f} "
           f"(tuned for ≥{meta['target_recall']*100:.0f}% recall of at-risk students)")

tab1, tab2, tab3 = st.tabs(["One student", "Whole class", "Evidence"])

with tab1:
    c1, c2, c3 = st.columns(3)
    s = {}
    with c1:
        st.subheader("Engagement")
        s["raised_hands"] = st.slider("Raised hands", 0, 100, 40)
        s["visited_resources"] = st.slider("Visited resources", 0, 100, 40)
        s["announcements_view"] = st.slider("Announcements viewed", 0, 100, 30)
        s["discussion"] = st.slider("Discussion posts", 0, 100, 30)
    with c2:
        st.subheader("Home & attendance")
        s["absence_days"] = st.selectbox("Absence days", ["Under-7", "Above-7"])
        s["parent_survey"] = st.selectbox("Parent answered survey", ["Yes", "No"])
        s["parent_satisfaction"] = st.selectbox("Parent satisfaction", ["Good", "Bad"])
        s["relation"] = st.selectbox("Responsible parent", ["Father", "Mum"])
    with c3:
        st.subheader("Course")
        s["stage"] = st.selectbox("Stage", ["lowerlevel", "MiddleSchool", "HighSchool"])
        s["grade"] = st.selectbox("Grade", [f"G-{i:02d}" for i in range(2, 13)])
        s["section"] = st.selectbox("Section", ["A", "B", "C"])
        s["topic"] = st.selectbox("Topic", ["IT", "Math", "Arabic", "Science", "English", "Quran", "Biology",
                                            "Spanish", "French", "History", "Chemistry", "Geology", "Physics"])
        s["semester"] = st.selectbox("Semester", ["F", "S"])
    row = pd.DataFrame([s])[meta["features"]]
    p = risk_of(model, row)
    a, b = st.columns(2)
    a.metric("Predicted risk of Low performance", f"{p*100:.0f}%")
    (b.error if p >= thr else b.success)("FLAG: needs support" if p >= thr else "Not flagged")
    st.subheader("What would move this student's risk most?")
    wi = what_if(model, s, [f for f in ACTIONABLE if f in meta["features"]])
    if wi.empty:
        st.write("No actionable change available for this student.")
    else:
        st.dataframe(wi.assign(risk_before=lambda d: (d.risk_before * 100).round(1),
                               risk_after=lambda d: (d.risk_after * 100).round(1),
                               risk_drop=lambda d: (d.risk_drop * 100).round(1)), hide_index=True)
    st.caption("Associational, not causal: this shows how the model's score changes, not a promised outcome.")

with tab2:
    st.write("Upload a CSV with the same columns as xAPI-Edu-Data (the `Class` column is optional).")
    up = st.file_uploader("Class CSV", type="csv")
    if up:
        try:
            cohort = normalise(pd.read_csv(up), require_target=False)
            X = cohort[meta["features"]]
            j = list(model.classes_).index("L")
            cohort["risk"] = model.predict_proba(X)[:, j]
            cohort["flagged"] = cohort["risk"] >= thr
            out = cohort.sort_values("risk", ascending=False)
            st.metric("Students flagged", f"{int(cohort.flagged.sum())} of {len(cohort)}")
            st.dataframe(out[["risk", "flagged"] + meta["features"]].round(3))
            st.download_button("Download ranked list", out.to_csv(index=False), "ranked_students.csv")
        except ValueError as e:
            st.error(str(e))

with tab3:
    if REPORT.exists():
        st.markdown(REPORT.read_text(encoding="utf-8"))
        for img in ["model_comparison", "feature_importance", "risk_distribution"]:
            f = Path(f"reports/{img}.png")
            if f.exists():
                st.image(str(f))
    else:
        st.info("Run the training script to generate the evidence report.")
