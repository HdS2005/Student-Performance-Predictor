"""Run every experiment on a CSV and write reports + the deployable model.

    python -m edm.train --data data/xAPI-Edu-Data.csv

All numbers in reports/ are produced by this script from the data you give it.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay  # noqa: E402

from .data import AT_RISK, FEATURE_SETS, LEVELS, load, split_xy  # noqa: E402
from .evaluate import (corrected_paired_ttest, cross_evaluate, fairness_table, pick_threshold,  # noqa: E402
                       summarise)
from .modeling import MODELS, build_pipeline  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)  # newer scikit-learn deprecates LogisticRegression(C)

DEFAULT_SET = "behaviour+context"


def run(df: pd.DataFrame, out_dir="reports", model_dir="models", n_splits=10, n_repeats=3, seed=0,
        target_recall=0.85, models=None, quiet=False) -> dict:
    out, mdir = Path(out_dir), Path(model_dir)
    out.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)
    log = (lambda *a: None) if quiet else print
    models = models or MODELS
    n = len(df)
    n_test = n // n_splits
    n_train = n - n_test

    # 1. model comparison (identical folds for every model -> paired comparison is valid)
    X, y = split_xy(df, DEFAULT_SET)
    folds, summary, oof = {}, {}, {}
    for m in models:
        log(f"[1/4] cross-validating {m} ...")
        f, p, _ = cross_evaluate(build_pipeline(m, DEFAULT_SET, seed), X, y, n_splits, n_repeats, seed)
        folds[m], oof[m], summary[m] = f, p, summarise(f)
    table = pd.DataFrame(summary).T
    real = [m for m in models if m != "majority"]
    best = table.loc[real, "macro_f1"].idxmax()

    tests = {}
    for other in [m for m in models if m != best]:
        t, p = corrected_paired_ttest(folds[best]["macro_f1"].to_numpy(), folds[other]["macro_f1"].to_numpy(),
                                      n_train, n_test)
        tests[other] = {"t": t, "p": p, "mean_diff": float((folds[best]["macro_f1"] - folds[other]["macro_f1"]).mean())}

    # 2. feature-set ablation (does demographics / context add anything?)
    ablation = {}
    for fs in FEATURE_SETS:
        log(f"[2/4] ablation: {best} on '{fs}' ...")
        Xf, yf = split_xy(df, fs)
        f, _, _ = cross_evaluate(build_pipeline(best, fs, seed), Xf, yf, n_splits, n_repeats, seed)
        ablation[fs] = summarise(f)
    ablation = pd.DataFrame(ablation).T

    # 3. importance, threshold, fairness for the chosen model
    log("[3/4] importance, threshold, fairness ...")
    _, p_best, imp = cross_evaluate(build_pipeline(best, DEFAULT_SET, seed), X, y, n_splits, 1, seed,
                                    with_importance=True)
    is_risk = (y == AT_RISK).to_numpy()
    thr = pick_threshold(p_best, is_risk, target_recall)
    fair = fairness_table(df, p_best, thr["threshold"])

    # 4. final model on all data
    log("[4/4] fitting final model ...")
    final = build_pipeline(best, DEFAULT_SET, seed).fit(X, y)
    meta = {"model": best, "feature_set": DEFAULT_SET, "features": list(X.columns), "threshold": thr["threshold"],
            "target_recall": target_recall, "n_train": n, "levels": LEVELS}
    joblib.dump({"model": final, "meta": meta}, mdir / "model.joblib")

    # figures
    _figures(out, table, imp, folds, oof, best, y)

    result = {
        "n_students": n, "class_counts": y.value_counts().to_dict(), "cv": f"{n_splits}-fold, repeated {n_repeats} time{'s' if n_repeats != 1 else ''}",
        "comparison": table.round(4).to_dict("index"), "best_model": best, "tests_vs_best": tests,
        "ablation": ablation.round(4).to_dict("index"), "importance": imp.round(4).to_dict(),
        "threshold": thr, "fairness": fair.round(4).to_dict("records"),
    }
    (out / "results.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    (out / "results.md").write_text(_markdown(result, table, ablation, imp, fair), encoding="utf-8")
    return result


def _figures(out, table, imp, folds, oof, best, y):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    t = table.sort_values("macro_f1")
    ax.barh(t.index, t["macro_f1"], xerr=t["macro_f1_std"], color="#2a6f97", ecolor="#555")
    ax.set_xlabel("Macro-F1 (mean ± std over folds)")
    ax.set_title("Model comparison (repeated stratified CV)")
    fig.tight_layout(); fig.savefig(out / "model_comparison.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    imp.sort_values().plot.barh(ax=ax, color="#2a6f97")
    ax.set_xlabel("Drop in macro-F1 when feature is shuffled")
    ax.set_title(f"Permutation importance ({best})")
    fig.tight_layout(); fig.savefig(out / "feature_importance.png", dpi=140); plt.close(fig)

    # confusion matrix from a single out-of-fold pass of the best model is not stored; use risk-probability histogram
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    p = oof[best]
    ax.hist(p[(y == AT_RISK).to_numpy()], bins=20, alpha=.7, label="truly at-risk (L)", color="#c1121f")
    ax.hist(p[(y != AT_RISK).to_numpy()], bins=20, alpha=.7, label="not at-risk (M/H)", color="#2a6f97")
    ax.set_xlabel("Predicted P(at-risk), out-of-fold"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "risk_distribution.png", dpi=140); plt.close(fig)


def _fmt(s, c):
    return f"{s[c]*100:.1f} ± {s[c + '_std']*100:.1f}"


def _markdown(r, table, ablation, imp, fair) -> str:
    L = [f"# Results (generated by `python -m edm.train`)\n",
         f"Students: {r['n_students']}  |  class counts: {r['class_counts']}  |  CV: {r['cv']}\n",
         "## Model comparison (features: behaviour + context)\n",
         "| Model | Accuracy % | Macro-F1 % | Quadratic kappa | At-risk recall % | At-risk precision % |",
         "|---|---|---|---|---|---|"]
    for m, s in table.iterrows():
        L.append(f"| {m} | {_fmt(s,'accuracy')} | {_fmt(s,'macro_f1')} | {s['qwk']:.2f} ± {s['qwk_std']:.2f} | "
                 f"{_fmt(s,'risk_recall')} | {_fmt(s,'risk_precision')} |")
    L += [f"\nBest by macro-F1: **{r['best_model']}**. Corrected paired t-test (Nadeau-Bengio) of the best model vs each other:\n",
          "| vs | mean ΔF1 | t | p |", "|---|---|---|---|"]
    for m, t in r["tests_vs_best"].items():
        L.append(f"| {m} | {t['mean_diff']*100:+.1f} pts | {t['t']:.2f} | {t['p']:.3f} |")
    L += ["\n(p ≥ 0.05 means the gap is within noise. Do not claim one model is better on a gap like that.)\n",
          "## Feature-set ablation (best model)\n", "| Features | Accuracy % | Macro-F1 % | At-risk recall % |", "|---|---|---|---|"]
    for fs, s in ablation.iterrows():
        L.append(f"| {fs} | {_fmt(s,'accuracy')} | {_fmt(s,'macro_f1')} | {_fmt(s,'risk_recall')} |")
    L += ["\n## Permutation importance (drop in macro-F1)\n", "| Feature | Drop |", "|---|---|"]
    L += [f"| {k} | {v:.4f} |" for k, v in imp.items()]
    t = r["threshold"]
    L += [f"\n## Early-warning threshold\n",
          f"Flag a student when P(at-risk) ≥ **{t['threshold']:.3f}** → catches {t['recall']*100:.0f}% of truly at-risk students, "
          f"{t['precision']*100:.0f}% of flagged students are truly at-risk, {t['flag_rate']*100:.0f}% of the class is flagged.\n",
          "## Fairness audit (out-of-fold, at that threshold)\n",
          "| Attribute | Group | n | at-risk n | Recall | False-alarm rate | Flag rate |", "|---|---|---|---|---|---|---|"]
    for _, f in fair.iterrows():
        L.append(f"| {f.attribute} | {f.group} | {f.n} | {f.at_risk_n} | {f.recall:.2f} | {f.false_alarm_rate:.2f} | {f.flag_rate:.2f} |")
    L.append("\nFigures: `model_comparison.png`, `feature_importance.png`, `risk_distribution.png`.\n")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/xAPI-Edu-Data.csv")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--target-recall", type=float, default=0.85)
    ap.add_argument("--demo", action="store_true", help="use SYNTHETIC data (smoke test only)")
    a = ap.parse_args()
    if a.demo:
        from .synthetic import make_synthetic
        df = make_synthetic()
        print("WARNING: synthetic data. These numbers are not real results.")
    else:
        df = load(a.data)
    r = run(df, n_repeats=a.repeats, target_recall=a.target_recall)
    print(f"\nBest model: {r['best_model']}. See reports/results.md")


if __name__ == "__main__":
    main()
