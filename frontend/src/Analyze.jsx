import { useState } from "react";
import { api } from "./api.js";
import { Button, Card, ErrorNote } from "./ui.jsx";
import SessionView from "./SessionView.jsx";

export default function Analyze({ onOpenPatient, health, role }) {
  const [file, setFile] = useState(null);
  const [patient, setPatient] = useState("");
  const [notes, setNotes] = useState("");
  const [literature, setLiterature] = useState(true);
  const [narrative, setNarrative] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [session, setSession] = useState(null);
  const [stage, setStage] = useState(null);
  const useAsync = health?.storage === "s3";

  const valid = file && /^[A-Za-z0-9_-]{1,64}$/.test(patient);

  async function submit(e) {
    e.preventDefault();
    setBusy(true); setError(""); setSession(null); setStage(null);
    try {
      if (useAsync) {        // large files: straight to S3, analysed by the worker
        setSession(await api.analyzeAsync(file, { patient_id: patient, notes, literature, narrative }, setStage));
      } else {
        const form = new FormData();
        form.append("file", file);
        form.append("patient_id", patient);
        form.append("notes", notes);
        form.append("literature", String(literature));
        form.append("narrative", String(narrative));
        setSession(await api.analyze(form));
      }
    } catch (err) { setError(err.message); }
    finally { setBusy(false); setStage(null); }
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[340px_1fr] gap-6 items-start">
      <Card title="New analysis">
        <form onSubmit={submit} className="space-y-3 text-sm">
          <label className="block">
            <span className="text-slate-600">Patient ID</span>
            <input value={patient} onChange={(e) => setPatient(e.target.value)} placeholder="e.g. chb01"
              className="mt-1 w-full border border-slate-300 rounded px-2 py-1.5" />
          </label>
          <label className="block">
            <span className="text-slate-600">EEG recording (.edf or .npz)</span>
            <input type="file" accept=".edf,.npz" onChange={(e) => setFile(e.target.files[0] || null)}
              className="mt-1 block w-full text-xs file:mr-3 file:px-3 file:py-1.5 file:rounded file:border-0 file:bg-slate-100" />
          </label>
          <label className="block">
            <span className="text-slate-600">Clinical notes <span className="text-slate-400">(optional)</span></span>
            <textarea value={notes} onChange={(e) => setNotes(e.target.value)} rows={7}
              placeholder="HPI, medications, prior EEG…  Do not paste data you are not permitted to process here."
              className="mt-1 w-full border border-slate-300 rounded px-2 py-1.5 font-mono text-xs" />
          </label>
          <div className="flex flex-col gap-1.5 text-slate-700">
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={literature} onChange={(e) => setLiterature(e.target.checked)} />
              Search literature (PubMed)
            </label>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={narrative} onChange={(e) => setNarrative(e.target.checked)} />
              Write narrative report
            </label>
          </div>
          <Button type="submit" disabled={!valid || busy} className="w-full">
            {busy ? "Analyzing…" : "Run analysis"}
          </Button>
          {busy && <Progress stage={stage} async={useAsync} />}
          {role === "viewer" && <p className="text-xs text-amber-700">Your role is viewer: analysing needs clinician access.</p>}
          <ErrorNote error={error} />
        </form>
      </Card>

      <div>
        {!session && !busy && (
          <Card>
            <div className="text-sm text-slate-500 py-10 text-center">
              Upload a recording to see detected events, the narrative report and figures.
              <div className="mt-2 text-xs">No data handy? Run <code className="bg-slate-100 px-1 rounded">neurodx synth demo.npz --seizures 2</code></div>
            </div>
          </Card>
        )}
        {busy && <Card><div className="h-40 animate-pulse bg-slate-100 rounded" /></Card>}
        {session && (
          <SessionView session={session} onOpenPatient={onOpenPatient}
            onUpdated={(s) => setSession((old) => ({ ...old, ...s }))} role={role} />
        )}
      </div>
    </div>
  );
}


function Progress({ stage, async }) {
  if (!async) return <p className="text-xs text-slate-500">Large recordings can take a minute.</p>;
  const steps = [["upload", "Uploading"], ["queued", "Queued"], ["running", "Analysing"], ["completed", "Done"]];
  const cur = steps.findIndex(([k]) => k === stage?.stage);
  return (
    <ol className="text-xs space-y-1">
      {steps.map(([k, label], i) => (
        <li key={k} className={i < cur ? "text-emerald-700" : i === cur ? "text-brand font-medium" : "text-slate-400"}>
          {i < cur ? "✓" : i === cur ? "●" : "○"} {label}
          {k === "upload" && i === cur && stage.progress != null && ` ${(stage.progress * 100).toFixed(0)}%`}
          {k === "queued" && stage?.session_id && i <= cur && <span className="text-slate-400"> · {stage.session_id}</span>}
        </li>
      ))}
    </ol>
  );
}
