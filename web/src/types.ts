export type Field = { name: string; kind: "number" | "choice"; options: string[] };
export type Meta = { model: string; threshold: number; target_recall: number; n_train: number; fields: Field[] };
export type WhatIf = { change: string; risk_before: number; risk_after: number; risk_drop: number };
export type Prediction = { risk: number; flagged: boolean; threshold: number; what_if: WhatIf[] };
export type CohortStudent = {
  id: number; risk: number; flagged: boolean; suggestion: string | null; risk_drop: number;
  grade: string; section: string; topic: string; absence_days: string; actual?: "L" | "M" | "H";
};
export type Cohort = { sample: boolean; threshold: number; total: number; flagged: number; students: CohortStudent[] };
export type Metric = Record<string, number>;
export type Report = {
  n_students: number; class_counts: Record<string, number>; cv: string;
  comparison: Record<string, Metric>; best_model: string;
  tests_vs_best: Record<string, { t: number; p: number; mean_diff: number }>;
  ablation: Record<string, Metric>; importance: Record<string, number>;
  threshold: { threshold: number; recall: number; precision: number; flag_rate: number };
  fairness: { attribute: string; group: string; n: number; at_risk_n: number; recall: number; false_alarm_rate: number; flag_rate: number }[];
};
