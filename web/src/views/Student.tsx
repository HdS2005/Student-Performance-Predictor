import { useEffect, useRef, useState } from "react";
import { predict } from "../api";
import RiskScale from "../components/RiskScale";
import { DEFAULTS, FIELD_LABEL, GROUPS, optionLabel } from "../labels";
import type { Meta, Prediction } from "../types";

export default function Student({ meta }: { meta: Meta }) {
  const [student, setStudent] = useState<Record<string, string | number>>(DEFAULTS);
  const [result, setResult] = useState<Prediction | null>(null);
  const [error, setError] = useState<string | null>(null);
  const seq = useRef(0);
  const fields = Object.fromEntries(meta.fields.map((f) => [f.name, f]));

  useEffect(() => {
    const id = ++seq.current;
    const t = setTimeout(() => {
      predict(student)
        .then((r) => { if (id === seq.current) { setResult(r); setError(null); } })
        .catch((e) => { if (id === seq.current) setError(e.message); });
    }, 150);
    return () => clearTimeout(t);
  }, [student]);

  const set = (k: string, v: string | number) => setStudent((s) => ({ ...s, [k]: v }));
  const top = result?.what_if.filter((w) => w.risk_drop > 0.005) ?? [];
  const maxDrop = Math.max(0.01, ...top.map((w) => w.risk_drop));

  return (
    <div className="split">
      <section aria-label="Student details">
        <h1>Check one student</h1>
        <p className="lede">Enter what you see in the course platform. The result updates as you type.</p>
        {GROUPS.map((g) => (
          <fieldset key={g.title} className="group">
            <legend>{g.title}</legend>
            {g.fields.filter((n) => fields[n]).map((name) => {
              const f = fields[name];
              const id = `f-${name}`;
              return (
                <div className="row" key={name}>
                  <label htmlFor={id}>{FIELD_LABEL[name] ?? name}</label>
                  {f.kind === "number" ? (
                    <div className="range">
                      <input id={id} type="range" min={0} max={100} value={student[name] as number}
                        onChange={(e) => set(name, Number(e.target.value))} />
                      <output htmlFor={id}>{student[name]}</output>
                    </div>
                  ) : (
                    <select id={id} value={student[name] as string} onChange={(e) => set(name, e.target.value)}>
                      {f.options.map((o) => <option key={o} value={o}>{optionLabel(o)}</option>)}
                    </select>
                  )}
                </div>
              );
            })}
          </fieldset>
        ))}
      </section>

      <aside className="readout" aria-live="polite" aria-label="Result">
        {error && <div className="notice bad" role="alert">{error}</div>}
        {result && (
          <>
            <p className="readout-label">Chance of Low performance</p>
            <p className={"readout-number" + (result.flagged ? " flagged" : "")}>{Math.round(result.risk * 100)}<span>%</span></p>
            <RiskScale risk={result.risk} threshold={result.threshold} />
            <p className={"verdict" + (result.flagged ? " flagged" : "")}>
              {result.flagged
                ? "Above the flag line. Plan a check-in with this student."
                : "Below the flag line. No action needed right now."}
            </p>

            <h2>What would lower it</h2>
            {top.length === 0 ? (
              <p className="muted">No single change moves this student's score much.</p>
            ) : (
              <ol className="drops">
                {top.map((w, i) => (
                  <li key={w.change} className={i === 0 ? "best" : undefined}>
                    <span className="drop-name">{w.change.replace("absence_days: Above-7 -> Under-7", "Cut absences to under 7 days")
                      .replace(/^(\w+) \+(\d+)$/, (_m, f, n) => `${FIELD_LABEL[f] ?? f}: +${n}`)}</span>
                    <span className="drop-bar"><i style={{ width: `${(w.risk_drop / maxDrop) * 100}%` }} /></span>
                    <span className="drop-val">−{(w.risk_drop * 100).toFixed(1)} pts</span>
                  </li>
                ))}
              </ol>
            )}
            <p className="fine">These are changes in the model's score, not promised results. Use them to decide where to start a conversation.</p>
          </>
        )}
      </aside>
    </div>
  );
}
