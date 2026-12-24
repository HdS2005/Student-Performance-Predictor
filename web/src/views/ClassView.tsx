import { useRef, useState } from "react";
import { scoreClass } from "../api";
import { optionLabel } from "../labels";
import type { Cohort, Meta } from "../types";

function toCsv(c: Cohort) {
  const head = ["rank", "risk_percent", "flagged", "grade", "section", "subject", "days_absent", "first_step"];
  const lines = c.students.map((s, i) =>
    [i + 1, (s.risk * 100).toFixed(1), s.flagged ? "yes" : "no", s.grade, s.section, s.topic,
      optionLabel(s.absence_days), s.suggestion ?? ""].map((v) => `"${String(v).replace(/"/g, '""')}"`).join(","));
  return [head.join(","), ...lines].join("\n");
}

export default function ClassView({ meta }: { meta: Meta }) {
  const [data, setData] = useState<Cohort | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [onlyFlagged, setOnlyFlagged] = useState(true);
  const [drag, setDrag] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  async function run(opts: { csv?: string; sample?: boolean }) {
    setBusy(true); setError(null);
    try { setData(await scoreClass(opts)); } catch (e) { setError((e as Error).message); setData(null); }
    finally { setBusy(false); }
  }
  async function onFile(f: File | undefined) {
    if (!f) return;
    if (f.size > 2_000_000) { setError("This file is larger than 2 MB. Split the class into smaller files."); return; }
    run({ csv: await f.text() });
  }
  function download() {
    if (!data) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([toCsv(data)], { type: "text/csv" }));
    a.download = "students-ranked-by-risk.csv"; a.click(); URL.revokeObjectURL(a.href);
  }

  const rows = data ? data.students.filter((s) => !onlyFlagged || s.flagged) : [];

  return (
    <>
      <h1>Rank a class</h1>
      <p className="lede">Upload a class list and see who to talk to first, with a suggested first step for each.</p>

      <div className={"drop" + (drag ? " over" : "")}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); onFile(e.dataTransfer.files[0]); }}>
        <p><strong>Drop a CSV here</strong> with the same columns as xAPI-Edu-Data. The Class column is optional.</p>
        <div className="actions">
          <button className="btn primary" onClick={() => input.current?.click()} disabled={busy}>Choose a CSV file</button>
          <button className="btn" onClick={() => run({ sample: true })} disabled={busy}>Try a sample class</button>
        </div>
        <input ref={input} type="file" accept=".csv,text/csv" hidden onChange={(e) => onFile(e.target.files?.[0])} />
      </div>

      {busy && <p className="muted" role="status">Scoring students…</p>}
      {error && <div className="notice bad" role="alert">{error}</div>}

      {data && (
        <section aria-label="Results">
          {data.sample && <div className="notice">This is made-up sample data, shown only to demonstrate the screen. These are not real students.</div>}
          <div className="summary">
            <p><strong>{data.flagged}</strong> of {data.total} students are above the flag line ({Math.round(meta.threshold * 100)}%).</p>
            <div className="actions">
              <label className="check"><input type="checkbox" checked={onlyFlagged} onChange={(e) => setOnlyFlagged(e.target.checked)} /> Show flagged only</label>
              <button className="btn" onClick={download}>Download ranked list</button>
            </div>
          </div>
          <div className="table-scroll">
            <table className="ledger">
              <thead>
                <tr><th>Rank</th><th>Student</th><th>Grade</th><th>Subject</th><th>Absent</th><th className="wide">Risk</th><th>First step</th></tr>
              </thead>
              <tbody>
                {rows.map((s, i) => (
                  <tr key={s.id} className={s.flagged ? "flagged" : undefined}>
                    <td>{data.students.indexOf(s) + 1}</td>
                    <td>#{s.id}</td>
                    <td>{s.grade}, {s.section}</td>
                    <td>{s.topic}</td>
                    <td>{optionLabel(s.absence_days)}</td>
                    <td className="wide">
                      <span className="mini"><i className={s.flagged ? "flagged" : undefined} style={{ width: `${s.risk * 100}%` }} /><b style={{ left: `${data.threshold * 100}%` }} /></span>
                      <span className="pct">{Math.round(s.risk * 100)}%</span>
                    </td>
                    <td>{s.flagged ? (s.suggestion ?? "Talk to the student") : <span className="muted">None needed</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {rows.length === 0 && <p className="muted pad">No students are above the flag line.</p>}
          </div>
        </section>
      )}
    </>
  );
}
