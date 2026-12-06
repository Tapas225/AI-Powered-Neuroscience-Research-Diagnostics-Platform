import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api.js";
import { Button, Card, ErrorNote } from "./ui.jsx";

const PAGES = [10, 20, 30, 60];

// Stacked-channel EEG viewer on a <canvas>: paging, gain, jump-to-event,
// seizure-probability shading under the traces and event bars on top.
export default function EEGViewer({ sessionId, events = [] }) {
  const [start, setStart] = useState(events[0] ? Math.max(0, events[0].onset_sec - 5) : 0);
  const [dur, setDur] = useState(20);
  const [gain, setGain] = useState(1);
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const canvas = useRef(null);

  const load = useCallback(async (s, d) => {
    setBusy(true); setError("");
    try { const r = await api.eeg(sessionId, s, d); setData(r); setStart(r.start); }
    catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }, [sessionId]);

  useEffect(() => { load(start, dur); }, [sessionId, dur]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const c = canvas.current;
    if (!c || !data) return;
    const dpr = window.devicePixelRatio || 1;
    const W = c.clientWidth, H = c.clientHeight;
    c.width = W * dpr; c.height = H * dpr;
    const g = c.getContext("2d");
    g.scale(dpr, dpr);
    g.clearRect(0, 0, W, H);
    const left = 64, right = 8, top = 14, bottom = 22;
    const pw = W - left - right, ph = H - top - bottom;
    const nCh = data.channels.length, lane = ph / nCh;
    const x = (t) => left + ((t - data.start) / data.duration) * pw;

    // probability shading (clipped to the plot area)
    g.save(); g.beginPath(); g.rect(left, 0, pw, H); g.clip();
    data.proba.t.forEach((t, i) => {
      const p = data.proba.p[i];
      if (p < 0.15) return;
      g.fillStyle = `rgba(220, 38, 38, ${Math.min(0.35, p * 0.35)})`;
      g.fillRect(x(t - 1), top, Math.max(1, (2 / data.duration) * pw), ph);
    });
    g.restore();
    // detected events
    events.forEach((e, i) => {
      if (e.offset_sec < data.start || e.onset_sec > data.start + data.duration) return;
      const a = Math.max(x(e.onset_sec), left), b = Math.min(x(e.offset_sec), left + pw);
      g.fillStyle = "#ea580c"; g.fillRect(a, 2, b - a, 6);
      g.fillStyle = "#9a3412"; g.font = "10px sans-serif"; g.fillText(`event ${i + 1}`, a + 2, 12);
    });
    // grid (1 s)
    g.strokeStyle = "#e2e8f0"; g.lineWidth = 1;
    g.fillStyle = "#64748b"; g.font = "10px sans-serif";
    const step = data.duration > 30 ? 5 : 1;
    for (let t = Math.ceil(data.start / step) * step; t <= data.start + data.duration; t += step) {
      g.beginPath(); g.moveTo(x(t), top); g.lineTo(x(t), top + ph); g.stroke();
      if (t % (step * (data.duration > 30 ? 2 : 2)) === 0) g.fillText(`${t}s`, x(t) - 8, H - 6);
    }
    // traces (robust-z units; ±4 z fills a lane at gain 1)
    const dt = 1 / data.sfreq;
    data.data.forEach((ch, ci) => {
      const mid = top + lane * (ci + 0.5);
      g.fillStyle = "#334155"; g.font = "10px ui-monospace, monospace";
      g.fillText(data.channels[ci], 4, mid + 3);
      g.strokeStyle = "#0f172a"; g.lineWidth = 0.7; g.beginPath();
      const scale = (lane / 2 / 4) * gain;
      ch.forEach((v, i) => {
        const px = x(data.start + i * dt);
        const py = mid - Math.max(-lane * 0.9, Math.min(lane * 0.9, v * scale));
        i ? g.lineTo(px, py) : g.moveTo(px, py);
      });
      g.stroke();
    });
  }, [data, gain, events]);

  const go = (s) => load(Math.max(0, s), dur);
  const total = data?.total_duration ?? 0;

  return (
    <Card title="EEG viewer"
      right={<span className="text-xs text-slate-500">
        {data ? `${data.start.toFixed(0)}–${(data.start + data.duration).toFixed(0)} s of ${total.toFixed(0)} s` : ""}
      </span>}>
      <div className="flex flex-wrap items-center gap-2 mb-2 text-sm">
        <Button variant="secondary" onClick={() => go(start - dur)} disabled={busy || start <= 0}>◀</Button>
        <Button variant="secondary" onClick={() => go(start + dur)} disabled={busy || start + dur >= total}>▶</Button>
        <select value={dur} onChange={(e) => setDur(Number(e.target.value))} className="border border-slate-300 rounded px-1.5 py-1">
          {PAGES.map((p) => <option key={p} value={p}>{p} s / page</option>)}
        </select>
        <label className="flex items-center gap-1 text-slate-600">gain
          <input type="range" min="0.25" max="4" step="0.25" value={gain} onChange={(e) => setGain(Number(e.target.value))} />
        </label>
        {events.map((e, i) => (
          <button key={i} className="text-xs text-brand underline" onClick={() => go(e.onset_sec - 5)}>event {i + 1}</button>
        ))}
        <input type="range" className="flex-1 min-w-32" min="0" max={Math.max(0, total - dur)} step="1"
          value={start} onChange={(e) => setStart(Number(e.target.value))} onMouseUp={(e) => go(Number(e.target.value))}
          onKeyUp={(e) => go(Number(e.target.value))} aria-label="position" />
      </div>
      <ErrorNote error={error} />
      <canvas ref={canvas} className={`w-full h-[460px] ${busy ? "opacity-60" : ""}`} />
      <p className="text-xs text-slate-500 mt-1">Preprocessed EEG (0.5–40 Hz, robust z). Red shading = seizure probability; orange bars = detected events.</p>
    </Card>
  );
}
