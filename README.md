# EduRisk: early-warning system for at-risk students

Upgrade of my B.Tech major project (*Educational Data Mining*, USICT GGSIPU). The original
trained three classifiers in Orange and reported accuracy. EduRisk turns that into something a
teacher could use: it **flags students who need help, explains why, and suggests what to change**.

Dataset: [xAPI-Edu-Data](https://www.kaggle.com/datasets/aljarah/xAPI-Edu-Data) (480 students, 16 features,
target `Class` = L / M / H). Put the CSV at `data/xAPI-Edu-Data.csv`.

## What is different from the original project

| Original (Orange) | EduRisk |
|---|---|
| Accuracy only, one 10-fold run | Repeated stratified CV, mean ± std, macro-F1, quadratic kappa, **at-risk recall/precision** |
| No baseline | Majority-class baseline; corrected paired t-test (Nadeau-Bengio) so "better" claims are honest |
| Imputation on the full dataset before CV | All preprocessing inside the CV pipeline (no leakage) |
| "Which model is best?" | "Who needs help?": threshold tuned for ≥85% recall of at-risk students |
| Feature ranking widget | Permutation importance on held-out folds + feature-set ablation (does demographics help?) |
| No fairness check | Recall and false-alarm rate per gender / nationality |
| Static report | Full-stack web app (React + FastAPI): single student, whole-class ranked list, what-if suggestions, evidence page |

## Run

```bash
pip install -r requirements.txt
python -m edm.train --data data/xAPI-Edu-Data.csv   # ~1-2 min; writes reports/ and models/model.joblib
pytest -q

# development: two terminals
uvicorn edm.api:app --reload                       # API on :8000
cd web && npm install && npm run dev               # UI on :5173 (proxies /api to :8000)

# production: one process serves API + built UI
cd web && npm install && npm run build && cd ..
uvicorn edm.api:app --port 8000                    # open http://localhost:8000
```

`python -m edm.train --demo` runs on **synthetic** data as a smoke test only; never quote those numbers.

## Deploy (Render, one service)

- Build: `pip install -r requirements.txt && python -m edm.train --data data/xAPI-Edu-Data.csv && cd web && npm install && npm run build`
- Start: `uvicorn edm.api:app --host 0.0.0.0 --port $PORT`
- Training runs at build time, so the model always matches the installed scikit-learn version.
- Check the dataset's licence before committing the CSV to a public repo.

## Architecture

```
React + TypeScript (web/)  --/api-->  FastAPI (edm/api.py)  -->  scikit-learn pipeline (models/model.joblib)
  Student: live risk + what-if          /api/predict                  trained by edm/train.py
  Class:   CSV upload, ranked list      /api/cohort                   reports/results.json
  Evidence: results page                /api/report, /api/meta
```

## Outputs (all generated from your data, nothing hard-coded)

- `reports/results.md`: comparison table, significance tests, ablation, importance, threshold, fairness
- `reports/*.png`: model comparison, importance, risk distribution
- `models/model.joblib`: final model + chosen threshold

## Design notes

- **Features**: engagement (hands, resources, announcements, discussion), attendance, parent survey,
  course context. Demographics are *not* model inputs; they are only used to audit fairness. The
  ablation in `results.md` shows whether adding them changes anything.
- **Metric choice**: classes are ordered (L < M < H), so quadratic-weighted kappa penalises predicting
  H for an L student more than M. Recall on L is what an early-warning system lives or dies on.
- **What-if** (`edm/advice.py`): re-scores the student with one behaviour improved. It is
  associational, not causal.

## Limitations (say these before an interviewer does)

- 480 students from one platform and period; results may not transfer.
- Engagement is partly a *consequence* of doing well, so it is a warning signal, not a proven cause.
- `Class` is a banded grade, not a continuous score.
- The threshold is tuned on out-of-fold predictions of the same data; a real deployment needs a
  separate later cohort to confirm it.

## Layout

```
edm/data.py      schema, loader, feature groups
edm/modeling.py  preprocessing + 5 models (majority baseline, LR, NB, RF, gradient boosting)
edm/evaluate.py  repeated CV, corrected t-test, importance, threshold, fairness
edm/advice.py    what-if suggestions
edm/train.py     runs everything, writes reports + model
edm/api.py       FastAPI: input validation, scoring, serves the built UI
web/             React + TS frontend (no UI framework; hand-built charts)
tests/           24 tests (loader, leakage-free pipeline, stats, threshold, fairness, API, end-to-end)
```
