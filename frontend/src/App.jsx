import { useEffect, useState } from "react";
import { api, getKey, getToken, setKey, setToken } from "./api.js";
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
  const [patient, setPatient] = useState("");
  const [me, setMe] = useState(null);
  const [showAuth, setShowAuth] = useState(false);

  const refresh = () => {
    api.health().then(setHealth).catch(() => setHealth(null));
    api.ready().then(setReady).catch((e) => setReady({ ready: false, reason: e.message }));
    api.me().then(setMe).catch((e) => setMe({ error: e.message }));
  };
  useEffect(refresh, []);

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
          <div className="ml-auto flex items-center gap-3 text-xs relative">
            <Status health={health} ready={ready} />
            <button onClick={() => setShowAuth(!showAuth)}
              className="border border-slate-300 rounded px-2 py-1 hover:bg-slate-50">
              {me?.role ? <>{me.name || me.subject} · <b>{me.role}</b></> : "Sign in"}
            </button>
            {showAuth && <AuthPanel onDone={() => { setShowAuth(false); refresh(); }} />}
          </div>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-6 py-6">
        {tab === "analyze" && <Analyze onOpenPatient={openPatient} health={health} role={me?.role} />}
        {tab === "patients" && <Patients initial={patient} role={me?.role} />}
        {tab === "monitoring" && <Monitoring />}
      </main>

      <footer className="max-w-6xl mx-auto px-6 pb-8 text-xs text-slate-400">
        Research prototype — not a medical device. Outputs must be reviewed by a qualified clinician.
        {health && <> · v{health.version}</>}
      </footer>
    </div>
  );
}

function AuthPanel({ onDone }) {
  const [token, setT] = useState(getToken());
  const [key, setK] = useState(getKey());
  return (
    <div className="absolute right-0 top-9 z-10 w-80 bg-white border border-slate-200 rounded-lg shadow-lg p-3 space-y-2">
      <label className="block">
        <span className="text-slate-600">Sign-in token (Cognito / OIDC)</span>
        <textarea rows={3} value={token} onChange={(e) => setT(e.target.value)} placeholder="eyJraWQi…"
          className="mt-1 w-full border border-slate-300 rounded px-2 py-1 font-mono text-[10px]" />
      </label>
      <label className="block">
        <span className="text-slate-600">or API key</span>
        <input type="password" value={key} onChange={(e) => setK(e.target.value)}
          className="mt-1 w-full border border-slate-300 rounded px-2 py-1" />
      </label>
      <div className="flex gap-2 justify-end">
        <button className="px-2 py-1 text-slate-600" onClick={() => { setToken(""); setKey(""); onDone(); }}>Sign out</button>
        <button className="px-2 py-1 bg-brand text-white rounded" onClick={() => { setToken(token); setKey(key); onDone(); }}>Save</button>
      </div>
      <p className="text-[10px] text-slate-400">Stored only in this browser. Local servers without auth need nothing here.</p>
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
          : (/X-API-Key|token/.test(ready?.reason || "") ? "sign in required" : "no trained model")}
    </span>
  );
}
