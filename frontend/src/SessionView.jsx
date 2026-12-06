import { useState } from "react";
import { api } from "./api.js";
import { Badge, Button, Card, ErrorNote, confidenceTone } from "./ui.jsx";
import EEGViewer from "./EEGViewer.jsx";

export default function SessionView({ session, onOpenPatient, onUpdated, role }) {
  const f = session.findings || {};
  const sid = session.session_id;
  const [error, setError] = useState("");
  const open = (p) => api.open(p).catch((e) => setError(e.message));
  const strat = f.analysis_strategy;
  const nar = f.narrative;

  return (
    <div className="space-y-4">
      <Card title={<>Session <span className="font-mono text-slate-500">{sid}</span></>}
        right={<div className="flex gap-2">
          <Button variant="secondary" onClick={() => open(`/sessions/${sid}/report`)}>Report</Button>
          {session.report_pdf && <Button variant="secondary" onClick={() => open(`/sessions/${sid}/report.pdf`)}>PDF</Button>}
          {session.interactive_html && <Button variant="secondary" onClick={() => open(`/sessions/${sid}/interactive`)}>Interactive</Button>}
        </div>}>
        <ErrorNote error={error} />
        <div className="flex items-start gap-3">
          <Badge tone={confidenceTone(f.confidence)}>
            {f.seizure_detected ? `${f.confidence} confidence` : "no seizure detected"}
          </Badge>
          <p className="text-sm leading-relaxed">{f.impression}</p>
        </div>
        <div className="mt-3 text-xs text-slate-500 flex flex-wrap gap-x-4 gap-y-1">
          <span>Patient{" "}
            <button className="text-brand underline" onClick={() => onOpenPatient?.(session.patient_id)}>
              {session.patient_id}</button></span>
          <span>Recording {session.recording_id}</span>
          <span>{f.recording_duration_sec?.toFixed(0)} s · {f.windows_analysed} windows</span>
          {strat && <span>Setting: {strat.arm.model} · thr {strat.arm.threshold.toFixed(2)} · smooth {strat.arm.smoothing} — {strat.reason}</span>}
        </div>
      </Card>

      <Card title="Detected events">
        {f.events?.length ? (
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-slate-500">
              <tr><th className="py-1">#</th><th>Onset</th><th>Offset</th><th>Peak P</th><th>Most involved channels</th></tr>
            </thead>
            <tbody>
              {f.events.map((e, i) => (
                <tr key={i} className="border-t border-slate-100">
                  <td className="py-1.5">{i + 1}</td><td>{e.onset_sec.toFixed(0)} s</td>
                  <td>{e.offset_sec.toFixed(0)} s</td><td>{e.peak_probability.toFixed(2)}</td>
                  <td className="font-mono text-xs">{e.top_channels.join(", ")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : <p className="text-sm text-slate-500">No events above threshold.</p>}
      </Card>

      {session.signal_path !== undefined && <EEGViewer sessionId={sid} events={f.events || []} />}

      {f.prediction && <PredictionCard p={f.prediction} />}

      {nar && (
        <Card title="Narrative" right={<span className="text-xs text-slate-500">{nar.writer}</span>}>
          <div className="text-sm space-y-2 leading-relaxed">
            <p><b>Summary.</b> {nar.sections.clinical_summary}</p>
            <p><b>Clinical correlation.</b> {nar.sections.clinical_correlation}</p>
            {nar.sections.considerations?.length > 0 && (
              <ul className="list-disc pl-5 text-slate-700">
                {nar.sections.considerations.map((c, i) => <li key={i}>{c}</li>)}
              </ul>
            )}
            {nar.warnings?.length > 0 && (
              <div className="text-xs text-amber-800 bg-amber-50 rounded px-2 py-1.5">
                Automatic checks: {nar.warnings.join(" · ")}
              </div>
            )}
          </div>
        </Card>
      )}

      {role === "viewer"
        ? <Card title="Clinician feedback"><p className="text-sm text-slate-500">Feedback needs clinician access.</p></Card>
        : <FeedbackPanel session={session} onUpdated={onUpdated} />}
    </div>
  );
}

function PredictionCard({ p }) {
  const ev = p.evaluation;
  return (
    <Card title={<>Seizure prediction <span className="text-xs font-normal text-slate-500">experimental</span></>}
      right={<span className="text-xs text-slate-500">SPH {p.config.sph_sec}s · SOP {p.config.sop_sec}s</span>}>
      {p.alarms.length ? (
        <ul className="text-sm space-y-1">
          {p.alarms.map((a, i) => (
            <li key={i}><Badge tone="amber">alarm</Badge> at {a.time_sec.toFixed(0)} s → seizure expected
              {" "}{a.window_start_sec.toFixed(0)}–{a.window_end_sec.toFixed(0)} s</li>
          ))}
        </ul>
      ) : <p className="text-sm text-slate-500">No pre-ictal alarm (max risk {p.max_risk.toFixed(2)}).</p>}
      {ev && <p className="text-xs text-slate-500 mt-2">Against annotations: {ev.predicted}/{ev.seizures} predicted,
        {" "}{ev.false_alarms} false alarm(s).</p>}
    </Card>
  );
}

function FeedbackPanel({ session, onUpdated }) {
  const events = session.findings?.events || [];
  const [labels, setLabels] = useState({});
  const [missed, setMissed] = useState([]);
  const [reviewedAll, setReviewedAll] = useState(true);
  const [comment, setComment] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const already = (session.feedback || []).length;

  async function send(verdict) {
    setBusy(true); setError("");
    const body = {
      verdict, reviewed_all: reviewedAll, comment,
      events: Object.entries(labels).map(([i, label]) => ({ index: Number(i), label })),
      missed: missed.filter((m) => m.onset !== "" && m.offset !== "")
        .map((m) => ({ onset_sec: Number(m.onset), offset_sec: Number(m.offset) })),
    };
    if (verdict === "agree") { body.events = []; body.missed = []; }
    try {
      const r = await api.feedback(session.session_id, body);
      setResult(r);
      onUpdated?.(await api.session(session.session_id));
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }

  const detailed = Object.keys(labels).length > 0 || missed.some((m) => m.onset !== "");

  return (
    <Card title="Clinician feedback"
      right={already ? <span className="text-xs text-slate-500">{already} review(s) recorded</span> : null}>
      <div className="space-y-3 text-sm">
        {events.map((e, i) => (
          <div key={i} className="flex items-center gap-3">
            <span className="w-40 text-slate-600">Event {i + 1} · {e.onset_sec.toFixed(0)}–{e.offset_sec.toFixed(0)} s</span>
            {["confirmed", "false_alarm"].map((l) => (
              <label key={l} className="flex items-center gap-1">
                <input type="radio" name={`ev${i}`} checked={labels[i + 1] === l}
                  onChange={() => setLabels({ ...labels, [i + 1]: l })} />
                {l === "confirmed" ? "real seizure" : "false alarm"}
              </label>
            ))}
          </div>
        ))}
        <div>
          <div className="text-slate-600 mb-1">Missed seizures</div>
          {missed.map((m, i) => (
            <div key={i} className="flex items-center gap-2 mb-1">
              <input type="number" min="0" placeholder="onset s" value={m.onset}
                onChange={(e) => setMissed(missed.map((x, j) => j === i ? { ...x, onset: e.target.value } : x))}
                className="w-24 border border-slate-300 rounded px-2 py-1" />
              <span>–</span>
              <input type="number" min="0" placeholder="offset s" value={m.offset}
                onChange={(e) => setMissed(missed.map((x, j) => j === i ? { ...x, offset: e.target.value } : x))}
                className="w-24 border border-slate-300 rounded px-2 py-1" />
              <button className="text-xs text-slate-500" onClick={() => setMissed(missed.filter((_, j) => j !== i))}>remove</button>
            </div>
          ))}
          <button className="text-xs text-brand underline" onClick={() => setMissed([...missed, { onset: "", offset: "" }])}>
            + add missed seizure</button>
        </div>
        <label className="flex items-center gap-2 text-slate-700">
          <input type="checkbox" checked={reviewedAll} onChange={(e) => setReviewedAll(e.target.checked)} />
          I reviewed the whole recording
        </label>
        <textarea value={comment} onChange={(e) => setComment(e.target.value)} rows={2} placeholder="Comment (optional)"
          className="w-full border border-slate-300 rounded px-2 py-1.5" />
        <div className="flex gap-2">
          <Button onClick={() => send("agree")} disabled={busy}>Agree with all findings</Button>
          <Button variant="secondary" onClick={() => send("disagree")} disabled={busy || !detailed}>
            Submit corrections</Button>
        </div>
        <ErrorNote error={error} />
        {result?.outcome_of_used_setting && (
          <div className="text-xs bg-sky-50 border border-sky-200 rounded px-3 py-2 text-sky-900">
            Score for this session's setting: <b>{result.outcome_of_used_setting.reward.toFixed(2)}</b>{" "}
            ({result.outcome_of_used_setting.tp} found, {result.outcome_of_used_setting.fp} false, {result.outcome_of_used_setting.fn} missed).
            Next analysis for this patient: threshold <b>{result.next_setting_for_patient.arm.threshold.toFixed(2)}</b>,
            smoothing <b>{result.next_setting_for_patient.arm.smoothing}</b> ({result.next_setting_for_patient.reason}).
          </div>
        )}
      </div>
    </Card>
  );
}
