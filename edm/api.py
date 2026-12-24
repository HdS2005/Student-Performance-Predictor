"""FastAPI backend for the EduRisk web app.   uvicorn edm.api:app --reload"""
from __future__ import annotations

import io
import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .advice import best_change_batch, risk_of, what_if
from .data import ACTIONABLE, CHOICES, NUMERIC, normalise
from .synthetic import make_synthetic

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("EDM_MODEL", ROOT / "models" / "model.joblib"))
REPORT_PATH = Path(os.getenv("EDM_REPORT", ROOT / "reports" / "results.json"))
DIST = ROOT / "web" / "dist"
MAX_ROWS = 5000
MAX_CSV_BYTES = 2_000_000

app = FastAPI(title="EduRisk")


@lru_cache(maxsize=1)
def bundle():
    if not MODEL_PATH.exists():
        raise HTTPException(503, "No trained model yet. Run: python -m edm.train --data data/xAPI-Edu-Data.csv")
    return joblib.load(MODEL_PATH)


class PredictIn(BaseModel):
    student: dict


class CohortIn(BaseModel):
    csv: str | None = Field(default=None, description="CSV text with the xAPI-Edu-Data columns")
    sample: bool = False


def _validate_student(s: dict, features: list[str]) -> pd.DataFrame:
    row = {}
    for f in features:
        if f not in s:
            raise HTTPException(422, f"Missing field: {f}")
        v = s[f]
        if f in NUMERIC:
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise HTTPException(422, f"{f} must be a number from 0 to 100")
            if not 0 <= v <= 100:
                raise HTTPException(422, f"{f} must be between 0 and 100")
        elif f in CHOICES and v not in CHOICES[f]:
            raise HTTPException(422, f"{f} must be one of {CHOICES[f]}")
        row[f] = v
    return pd.DataFrame([row])[features]


@app.get("/api/meta")
def meta():
    b = bundle()["meta"]
    fields = [{"name": f, "kind": "number" if f in NUMERIC else "choice", "options": CHOICES.get(f, [])}
              for f in b["features"]]
    return {"model": b["model"], "threshold": b["threshold"], "target_recall": b["target_recall"],
            "n_train": b["n_train"], "fields": fields}


@app.post("/api/predict")
def predict(body: PredictIn):
    b = bundle()
    model, meta_ = b["model"], b["meta"]
    row = _validate_student(body.student, meta_["features"])
    risk = risk_of(model, row)
    wi = what_if(model, row.iloc[0].to_dict(), [f for f in ACTIONABLE if f in meta_["features"]])
    return {"risk": risk, "flagged": risk >= meta_["threshold"], "threshold": meta_["threshold"],
            "what_if": wi.to_dict("records")}


@app.post("/api/cohort")
def cohort(body: CohortIn):
    b = bundle()
    model, meta_ = b["model"], b["meta"]
    if body.sample:
        df = make_synthetic(60, seed=7)
    elif body.csv:
        if len(body.csv.encode()) > MAX_CSV_BYTES:
            raise HTTPException(413, "CSV is larger than 2 MB")
        try:
            df = normalise(pd.read_csv(io.StringIO(body.csv)), require_target=False)
        except ValueError as e:
            raise HTTPException(422, str(e))
        except Exception:
            raise HTTPException(422, "Could not read this file as CSV")
    else:
        raise HTTPException(422, "Send csv text or sample=true")
    if len(df) == 0 or len(df) > MAX_ROWS:
        raise HTTPException(422, f"CSV must have between 1 and {MAX_ROWS} students")
    X = df[meta_["features"]]
    res = best_change_batch(model, X)
    thr = meta_["threshold"]
    rows = []
    for i in df.index:
        r = {"id": int(i) + 1, "risk": float(res.risk[i]), "flagged": bool(res.risk[i] >= thr),
             "suggestion": res.suggestion[i] or None, "risk_drop": float(res.risk_drop[i])}
        for k in ("grade", "section", "topic", "absence_days"):
            r[k] = df.at[i, k]
        if "performance" in df.columns:
            r["actual"] = df.at[i, "performance"]
        rows.append(r)
    rows.sort(key=lambda r: -r["risk"])
    return {"sample": body.sample, "threshold": thr, "total": len(rows),
            "flagged": sum(r["flagged"] for r in rows), "students": rows}


@app.get("/api/report")
def report():
    if not REPORT_PATH.exists():
        raise HTTPException(404, "No report yet. Run: python -m edm.train --data data/xAPI-Edu-Data.csv")
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))


if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = (DIST / path).resolve()
        if path and f.is_file() and DIST in f.parents:
            return FileResponse(f)
        return FileResponse(DIST / "index.html")
