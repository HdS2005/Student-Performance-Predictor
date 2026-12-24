import { useEffect, useState } from "react";
import { getMeta } from "./api";
import type { Meta } from "./types";
import Student from "./views/Student";
import ClassView from "./views/ClassView";
import Evidence from "./views/Evidence";

const TABS = [
  { id: "student", label: "Student" },
  { id: "class", label: "Class" },
  { id: "evidence", label: "Evidence" },
] as const;
type Tab = (typeof TABS)[number]["id"];

function initialTab(): Tab {
  const h = window.location.hash.replace("#", "");
  return TABS.some((t) => t.id === h) ? (h as Tab) : "student";
}

export default function App() {
  const [tab, setTab] = useState<Tab>(initialTab);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => { getMeta().then(setMeta).catch((e) => setError(e.message)); }, []);
  useEffect(() => { window.location.hash = tab; }, [tab]);

  return (
    <>
      <header className="masthead">
        <div className="wrap masthead-row">
          <div className="brand">
            <span className="brand-name">EduRisk</span>
            <span className="brand-sub">Early warning for teachers</span>
          </div>
          <nav aria-label="Sections">
            {TABS.map((t) => (
              <button key={t.id} className="tab" aria-current={tab === t.id ? "page" : undefined} onClick={() => setTab(t.id)}>
                {t.label}
              </button>
            ))}
          </nav>
        </div>
      </header>
      <main className="wrap">
        {error && (
          <div className="notice bad" role="alert">
            <strong>The server is not ready.</strong> {error}
          </div>
        )}
        {meta && tab === "student" && <Student meta={meta} />}
        {meta && tab === "class" && <ClassView meta={meta} />}
        {tab === "evidence" && <Evidence />}
      </main>
      <footer className="wrap foot">
        Built on the public xAPI-Edu-Data set (480 students). A warning signal for teachers to act on, not a verdict on a student.
      </footer>
    </>
  );
}
