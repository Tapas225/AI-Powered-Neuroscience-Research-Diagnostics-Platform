import { useEffect, useState } from "react";
import { api } from "./api.js";
import { Badge, Button, Card, ErrorNote, driftTone } from "./ui.jsx";

export default function Monitoring() {
  const [rep, setRep] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const load = () => {
    setBusy(true); setError("");
    api.drift().then(setRep).catch((e) => setError(e.message)).finally(() => setBusy(false));
  };
  useEffect(load, []);

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-3">
        <h1 className="text-base font-semibold">Model monitoring</h1>
        {rep?.status && <Badge tone={driftTone(rep.status)}>{rep.status.replace("_", " ")}</Badge>}
        <Button variant="secondary" className="ml-auto" onClick={load} disabled={busy}>Refresh</Button>
      </div>
      <ErrorNote error={error} />
      {rep && (
        <>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <Stat label="Model" value={rep.model} />
            <Stat label="Sessions monitored" value={rep.sessions ?? 0} />
            <Stat label="Max PSI" value={rep.max_psi?.toFixed(3) ?? "–"} hint="> 0.25 = drift" />
            <Stat label="Feedback score (recent)"
              value={rep.outcomes ? rep.outcomes.mean_score_recent.toFixed(2) : "–"}
              hint={rep.outcomes ? `${rep.outcomes.feedback_sessions} reviewed sessions` : "no feedback yet"} />
          </div>
          {rep.message && <p className="text-sm text-slate-600">{rep.message}</p>}
          {rep.features && (
            <Card title="Input features vs training data">
              <table className="w-full text-sm">
                <thead className="text-left text-xs text-slate-500">
                  <tr><th className="py-1">Feature</th><th>Training median</th><th>Recent median</th>
                    <th>PSI</th><th>Effect</th><th>Status</th></tr>
                </thead>
                <tbody>
                  {Object.entries(rep.features).map(([k, v]) => (
                    <tr key={k} className="border-t border-slate-100">
                      <td className="py-1.5 font-mono text-xs">{k}</td>
                      <td>{v.ref_median.toFixed(3)}</td><td>{v.cur_median.toFixed(3)}</td>
                      <td>{v.psi.toFixed(3)}</td><td>{v.effect.toFixed(2)}</td>
                      <td><Badge tone={driftTone(v.status)}>{v.status}</Badge></td>
                    </tr>
                  ))}
                  <tr className="border-t border-slate-200">
                    <td className="py-1.5 font-mono text-xs">window probability</td>
                    <td colSpan={2} className="text-xs text-slate-500">
                      positive rate {rep.prediction.ref_positive_rate} → {rep.prediction.cur_positive_rate}</td>
                    <td>{rep.prediction.psi.toFixed(3)}</td><td>{rep.prediction.mean_shift.toFixed(2)}</td>
                    <td><Badge tone={driftTone(rep.prediction.status)}>{rep.prediction.status}</Badge></td>
                  </tr>
                </tbody>
              </table>
              <p className="text-xs text-slate-500 mt-3">
                PSI &lt; 0.10 stable · 0.10–0.25 watch · &gt; 0.25 drift. A feature is only flagged when its median
                also moves by a practical amount (effect ≥ 0.5). Amplitude features are in µV, before normalisation.
              </p>
            </Card>
          )}
        </>
      )}
    </div>
  );
}

function Stat({ label, value, hint }) {
  return (
    <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
      <div className="text-xs text-slate-500">{label}</div>
      <div className="text-xl font-semibold mt-0.5">{value}</div>
      {hint && <div className="text-xs text-slate-400 mt-0.5">{hint}</div>}
    </div>
  );
}
