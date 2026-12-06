import { useEffect, useState } from "react";
import { api, getKey, setKey } from "./api.js";
import Analyze from "./Analyze.jsx";
import Patients from "./Patients.jsx";
import Monitoring from "./Monitoring.jsx";

const TABS = [
  { id: "analyze", label: "Analyze recording" },
  { id: "patients", label: "Patients" },
  { id: "monitoring", label: "Monitoring" },
];

export default function App() {
  const [tab, setTab] = useState("analyze");
  const [health, setHealth] = useState(null);
  const [ready, setReady] = useState(null);
  const [key, setKeyState] = useState(getKey());
  const [patient, setPatient] = useState("");

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
    api.ready().then(setReady).catch((e) => setReady({ ready: false, reason: e.message }));
  }, []);

  const openPatient = (pid) => { setPatient(pid); setTab("patients"); };

  return (
    <div className="min-h-screen">
      <header className="bg-white border-b border-slate-200">
        <div className="max-w-6xl mx-auto px-6 h-14 flex items-center gap-6">
          <div className="flex items-baseline gap-2">
            <span className="font-semibold text-lg tracking-tight">NeuroDx</span>
            <span className="text-xs text-slate-500">EEG review dashboard</span>
          </div>
          <nav className="flex gap-1">
            {TABS.map((t) => (
              <button key={t.id} onClick={() => setTab(t.id)}
                className={`px-3 py-1.5 rounded-md text-sm ${tab === t.id
                  ? "bg-brand text-white" : "text-slate-600 hover:bg-slate-100"}`}>
                {t.label}
              </button>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-3 text-xs">
            <Status health={health} ready={ready} />
            <input type="password" placeholder="API key" value={key}
              onChange={(e) => { setKeyState(e.target.value); setKey(e.target.value); }}
              className="w-36 border border-slate-300 rounded px-2 py-1" aria-label="API key" />
          </div>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-6 py-6">
        {tab === "analyze" && <Analyze onOpenPatient={openPatient} />}
        {tab === "patients" && <Patients initial={patient} />}
        {tab === "monitoring" && <Monitoring />}
      </main>

      <footer className="max-w-6xl mx-auto px-6 pb-8 text-xs text-slate-400">
        Research prototype — not a medical device. Outputs must be reviewed by a qualified clinician.
        {health && <> · v{health.version}</>}
      </footer>
    </div>
  );
}

function Status({ health, ready }) {
  if (!health) return <span className="text-red-600">API unreachable</span>;
  const ok = ready?.ready;
  return (
    <span className="flex items-center gap-1.5 text-slate-600" title={ready?.reason || ""}>
      <span className={`inline-block w-2 h-2 rounded-full ${ok ? "bg-emerald-500" : "bg-amber-500"}`} />
      {ok ? <>model <b>{ready.model}</b>{ready.model_version ? ` · ${ready.model_version}` : ""}</>
          : (ready?.reason?.includes("X-API-Key") ? "needs API key" : "no trained model")}
    </span>
  );
}
