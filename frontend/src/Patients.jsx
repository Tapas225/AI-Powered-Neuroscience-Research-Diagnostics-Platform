import { useEffect, useState } from "react";
import { api } from "./api.js";
import { Badge, Button, Card, ErrorNote, fmtTime } from "./ui.jsx";
import SessionView from "./SessionView.jsx";

export default function Patients({ initial = "", role }) {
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

  // live status: poll while any session is still queued / running
  const pending = sessions?.some((s) => s.status === "queued" || s.status === "running");
  useEffect(() => {
    if (!pending) return undefined;
    const t = setInterval(() => api.patientSessions(pid).then((s) => setSessions(s.reverse())).catch(() => {}), 3000);
    return () => clearInterval(t);
  }, [pending, pid]);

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

      {sessions?.length > 0 && <Timeline sessions={sessions} onPick={pick} />}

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
                      <td className="space-x-1">{s.status !== "completed"
                        ? <Badge tone={s.status === "failed" ? "red" : "blue"}>{s.status === "running" || s.status === "queued" ? `${s.status}…` : s.status}</Badge>
                        : s.seizure_detected ? <Badge tone="red">{s.n_events} event{s.n_events === 1 ? "" : "s"}</Badge> : <Badge tone="green">none</Badge>}
                        {s.reviewed && <Badge tone="slate">reviewed</Badge>}</td>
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

      {selected && <SessionView session={selected} role={role} onUpdated={(s) => { setSelected(s); load(); }} />}
    </div>
  );
}

// Sessions over time: dot height = peak seizure probability, size = number of events,
// ring = clinician-reviewed, triangle = prediction alarm raised.
function Timeline({ sessions, onPick }) {
  const done = sessions.filter((s) => s.status === "completed").slice().reverse();
  if (done.length === 0) return null;
  const ts = done.map((s) => new Date(s.created_at).getTime());
  const t0 = Math.min(...ts), t1 = Math.max(...ts);
  const W = 900, H = 160, L = 40, R = 16, T = 26, B = 26;
  const x = (t) => L + (t1 === t0 ? (W - L - R) / 2 : ((t - t0) / (t1 - t0)) * (W - L - R));
  const y = (p) => T + (1 - (p ?? 0)) * (H - T - B);
  const sameDay = t1 - t0 < 36 * 3600 * 1000;
  const fmt = (t) => sameDay
    ? new Date(t).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })
    : new Date(t).toLocaleDateString(undefined, { month: "short", day: "numeric" });
  return (
    <Card title="Timeline" right={<span className="text-xs text-slate-500">peak seizure probability per session</span>}>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-40">
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke="#e2e8f0" />
            <text x={L - 6} y={y(v) + 3} fontSize="10" textAnchor="end" fill="#64748b">{v}</text>
          </g>
        ))}
        <polyline fill="none" stroke="#cbd5e1" strokeWidth="1"
          points={done.map((s, i) => `${x(ts[i])},${y(s.peak_probability)}`).join(" ")} />
        {done.map((s, i) => {
          const r = 4 + Math.min(6, (s.n_events || 0) * 2);
          return (
            <g key={s.session_id} className="cursor-pointer" onClick={() => onPick(s.session_id)}>
              <title>{`${new Date(s.created_at).toLocaleString()} · ${s.recording_id} · ${s.n_events} event(s) · P ${(s.peak_probability ?? 0).toFixed(2)}${s.feedback_score != null ? ` · feedback ${s.feedback_score.toFixed(2)}` : ""}`}</title>
              <circle cx={x(ts[i])} cy={y(s.peak_probability)} r={r} fill={s.seizure_detected ? "#dc2626" : "#10b981"} fillOpacity="0.8"
                stroke={s.reviewed ? "#1f4e79" : "white"} strokeWidth={s.reviewed ? 2 : 1} />
              {s.prediction_alarms > 0 && (
                <path d={`M ${x(ts[i]) - 4} 4 L ${x(ts[i]) + 4} 4 L ${x(ts[i])} 11 Z`} fill="#d97706" />
              )}
            </g>
          );
        })}
        <text x={L} y={H - 6} fontSize="10" fill="#64748b">{fmt(t0)}</text>
        <text x={W - R} y={H - 6} fontSize="10" fill="#64748b" textAnchor="end">{fmt(t1)}</text>
      </svg>
      <div className="flex gap-4 text-xs text-slate-500">
        <span><span className="inline-block w-2 h-2 rounded-full bg-red-600 mr-1" />seizure detected</span>
        <span><span className="inline-block w-2 h-2 rounded-full bg-emerald-500 mr-1" />none</span>
        <span>blue ring = reviewed</span><span>▼ = prediction alarm</span><span>click a dot to open</span>
      </div>
    </Card>
  );
}
