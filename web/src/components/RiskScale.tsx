type Props = { risk: number; threshold: number };

/** A 0-100% ruler with the flag line marked, like a register margin. */
export default function RiskScale({ risk, threshold }: Props) {
  const pct = (n: number) => `${(n * 100).toFixed(1)}%`;
  const flagged = risk >= threshold;
  return (
    <div className="scale" role="img" aria-label={`Predicted risk ${Math.round(risk * 100)} percent. Flag line at ${Math.round(threshold * 100)} percent.`}>
      <div className="scale-track">
        <div className={"scale-fill" + (flagged ? " flagged" : "")} style={{ width: pct(risk) }} />
        <div className="scale-flag" style={{ left: pct(threshold) }}><span>Flag line {Math.round(threshold * 100)}%</span></div>
      </div>
      <div className="scale-ends"><span>0%</span><span>50%</span><span>100%</span></div>
    </div>
  );
}
