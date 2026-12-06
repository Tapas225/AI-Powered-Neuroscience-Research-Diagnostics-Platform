import { useEffect, useState } from "react";
import { api } from "./api.js";
import { Badge, Button, Card, ErrorNote, fmtTime } from "./ui.jsx";
import SessionView from "./SessionView.jsx";

export default function Patients({ initial = "" }) {
  const [pid, setPid] = useState(initial);
  const [sessions, setSessions] = useState(null);
  const [policy, setPolicy] = useState(null);
  const [selected, setSelected] = useState(null);
  const [error, setError] = useState("");

  async function load(id = pid) {
    if (!id) return;
    setError(""); setSelected(null);
    try {
      const [s, p] = await Promise.all([
        api.patientSessions(id),
        api.patientPolicy(id).catch(() => null),
      ]);
      setSessions(s.reverse()); setPolicy(p);
    } catch (e) { setError(e.message); setSessions(null); }
  }

  useEffect(() => { if (initial) load(initial); }, [initial]); // eslint-disable-line react-hooks/exhaustive-deps

  async function pick(id) {
    try { setSelected(await api.session(id)); } catch (e) { setError(e.message); }
  }

  return (
    <div className="space-y-4">
      <form onSubmit={(e) => { e.preventDefault(); load(); }} className="flex gap-2">
        <input value={pid} onChange={(e) => setPid(e.target.value)} placeholder="Patient ID"
          className="border border-slate-300 rounded px-2 py-1.5 text-sm w-64" />
        <Button type="submit">Open</Button>
      </form>
      <ErrorNote error={error} />

      {sessions && (
        <div className="grid grid-cols-1 lg:grid-cols-[1fr_320px] gap-4 items-start">
          <Card title={`Sessions (${sessions.length})`}>
            {sessions.length === 0 ? <p className="text-sm text-slate-500">No sessions for this patient.</p> : (
              <table className="w-full text-sm">
                <thead className="text-left text-xs text-slate-500">
                  <tr><th className="py-1">When</th><th>Recording</th><th>Model</th><th>Result</th><th /></tr>
                </thead>
                <tbody>
                  {sessions.map((s) => (
                    <tr key={s.session_id} className="border-t border-slate-100">
                      <td className="py-1.5 text-xs">{fmtTime(s.created_at)}</td>
                      <td className="font-mono text-xs">{s.recording_id}</td>
                      <td>{s.model}</td>
                      <td>{s.status !== "completed" ? <Badge tone={s.status === "failed" ? "red" : "slate"}>{s.status}</Badge>
                        : s.seizure_detected ? <Badge tone="red">seizure</Badge> : <Badge tone="green">none</Badge>}</td>
                      <td>{s.status === "completed" &&
                        <button className="text-brand text-xs underline" onClick={() => pick(s.session_id)}>view</button>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </Card>

          <Card title="Learned analysis setting">
            {!policy ? <p className="text-sm text-slate-500">Adaptive policy disabled.</p> : (
              <div className="text-sm space-y-2">
                <div>
                  <div className="text-2xl font-semibold">thr {policy.next_setting.arm.threshold.toFixed(2)}</div>
                  <div className="text-slate-600">{policy.next_setting.arm.model} · smoothing {policy.next_setting.arm.smoothing}</div>
                  <div className="text-xs text-slate-500 mt-1">{policy.next_setting.reason}</div>
                </div>
                <table className="w-full text-xs mt-2">
                  <thead className="text-left text-slate-500"><tr><th>Top settings</th><th className="text-right">score</th></tr></thead>
                  <tbody>
                    {policy.top_settings.map((t, i) => (
                      <tr key={i} className="border-t border-slate-100">
                        <td className="py-1">{t.arm.model} · {t.arm.threshold.toFixed(2)} · {t.arm.smoothing}</td>
                        <td className="text-right">{t.expected_reward.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>
        </div>
      )}

      {selected && <SessionView session={selected} onUpdated={(s) => { setSelected(s); load(); }} />}
    </div>
  );
}
