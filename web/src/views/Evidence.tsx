import { useEffect, useState } from "react";
import { getReport } from "../api";
import { FIELD_LABEL } from "../labels";
import type { Report } from "../types";

const MODEL_NAME: Record<string, string> = {
  majority: "Always guess the biggest class (baseline)", logistic: "Logistic regression",
  naive_bayes: "Naive Bayes", random_forest: "Random forest", grad_boosting: "Gradient boosting",
};
const SET_NAME: Record<string, string> = {
  behaviour: "Participation and attendance only", "behaviour+context": "Plus course details (used by the app)",
  all: "Plus gender, nationality, birthplace",
};
const pc = (n: number, d = 1) => `${(n * 100).toFixed(d)}%`;

export default function Evidence() {
  const [r, setR] = useState<Report | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { getReport().then(setR).catch((e) => setError(e.message)); }, []);

  if (error) return (
    <>
      <h1>How well does it work?</h1>
      <div className="notice">{error}</div>
    </>
  );
  if (!r) return <p className="muted" role="status">Loading…</p>;

  const models = Object.entries(r.comparison);
  const maxImp = Math.max(...Object.values(r.importance), 0.0001);
  const gaps = (["gender", "nationality"] as const).map((a) => {
    const g = r.fairness.filter((x) => x.attribute === a && !Number.isNaN(x.recall));
    if (g.length < 2) return null;
    const lo = g.reduce((m, x) => (x.recall < m.recall ? x : m));
    const hi = g.reduce((m, x) => (x.recall > m.recall ? x : m));
    return { a, gap: hi.recall - lo.recall, lo, hi };
  }).filter(Boolean) as { a: string; gap: number; lo: Report["fairness"][0]; hi: Report["fairness"][0] }[];

  return (
    <>
      <h1>How well does it work?</h1>
      <p className="lede">
        Tested on {r.n_students} students ({r.class_counts.L ?? 0} Low, {r.class_counts.M ?? 0} Medium, {r.class_counts.H ?? 0} High)
        using {r.cv} cross-validation. Every number below was produced by the training script from the dataset.
      </p>

      <h2>Which model, and is it better than guessing?</h2>
      <div className="table-scroll">
        <table className="ledger">
          <thead><tr><th>Model</th><th className="wide">Macro-F1</th><th>Accuracy</th><th>Catches Low students</th><th>Flags that are right</th><th>Against the best</th></tr></thead>
          <tbody>
            {models.map(([k, m]) => {
              const t = r.tests_vs_best[k];
              const verdict = k === r.best_model ? "Best" : !t ? "" : t.p < 0.05 ? `Worse (${t.p < 0.001 ? "p<0.001" : "p=" + t.p.toFixed(3)})` : `Same within noise (p=${t.p.toFixed(2)})`;
              return (
                <tr key={k} className={k === r.best_model ? "best-row" : undefined}>
                  <td>{MODEL_NAME[k] ?? k}</td>
                  <td className="wide"><span className="mini ink"><i style={{ width: `${m.macro_f1 * 100}%` }} /></span><span className="pct">{pc(m.macro_f1)} ± {pc(m.macro_f1_std)}</span></td>
                  <td>{pc(m.accuracy)}</td><td>{pc(m.risk_recall)}</td><td>{pc(m.risk_precision)}</td><td>{verdict}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="fine">Macro-F1 averages the score for Low, Medium and High, so the small Low class counts as much as the big one. "Same within noise" means the gap is smaller than the fold-to-fold variation, so the models cannot be told apart on this data.</p>

      <h2>Where the flag line sits</h2>
      <p>
        A student is flagged at {pc(r.threshold.threshold, 0)} predicted risk or higher. In testing this catches {pc(r.threshold.recall, 0)} of the
        students who really ended up Low. {pc(r.threshold.precision, 0)} of flagged students were truly Low, and {pc(r.threshold.flag_rate, 0)} of
        the class gets flagged. Lowering the line catches more students and raises more false alarms.
      </p>

      <h2>Which signals matter most</h2>
      <ul className="bars">
        {Object.entries(r.importance).map(([k, v]) => (
          <li key={k}>
            <span className="bar-name">{FIELD_LABEL[k] ?? k}</span>
            <span className="drop-bar"><i style={{ width: `${Math.max(0, v / maxImp) * 100}%` }} /></span>
            <span className="drop-val">{(Math.abs(v) < 0.0005 ? 0 : v).toFixed(3)}</span>
          </li>
        ))}
      </ul>
      <p className="fine">Score lost when this signal is scrambled on students the model has not seen. Bigger means the model leans on it more. This shows what predicts Low performance, not what causes it.</p>

      <h2>Do background details help?</h2>
      <div className="table-scroll">
        <table className="ledger">
          <thead><tr><th>Information used</th><th>Macro-F1</th><th>Catches Low students</th></tr></thead>
          <tbody>
            {Object.entries(r.ablation).map(([k, m]) => (
              <tr key={k}><td>{SET_NAME[k] ?? k}</td><td>{pc(m.macro_f1)} ± {pc(m.macro_f1_std)}</td><td>{pc(m.risk_recall)}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="fine">The app never uses gender, nationality or birthplace. They are only used below, to check the model treats groups alike.</p>

      <h2>Does it treat groups alike?</h2>
      <div className="table-scroll">
        <table className="ledger">
          <thead><tr><th>Group</th><th>Students</th><th>Low students</th><th>Caught</th><th>False alarms</th></tr></thead>
          <tbody>
            {r.fairness.map((f) => (
              <tr key={f.attribute + f.group}>
                <td>{f.attribute === "gender" ? "Gender" : "Nationality"}: {f.group}</td><td>{f.n}</td><td>{f.at_risk_n}</td>
                <td>{Number.isNaN(f.recall) ? "n/a" : pc(f.recall, 0)}</td><td>{pc(f.false_alarm_rate, 0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {gaps.map((g) => (
        <p key={g.a} className="fine">
          Largest {g.a} gap in catching Low students: {pc(g.gap, 0)} ({g.hi.group} {pc(g.hi.recall, 0)} vs {g.lo.group} {pc(g.lo.recall, 0)}).
          {g.gap > 0.1 ? (Math.min(g.lo.at_risk_n, g.hi.at_risk_n) < 15 ? " One of these groups has fewer than 15 Low students, so the gap may be chance." : " That is large enough to review before using this with real students.") : ""}
        </p>
      ))}

      <h2>Limits</h2>
      <ul className="plain">
        <li>One platform and one period, {r.n_students} students. Results may not carry over to another school.</li>
        <li>Engagement partly follows from doing well, so these are warning signs, not proven causes.</li>
        <li>The flag line was tuned on the same data. Check it on a later class before relying on it.</li>
      </ul>
    </>
  );
}
