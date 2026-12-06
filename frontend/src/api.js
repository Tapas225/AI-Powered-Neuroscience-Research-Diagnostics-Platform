// Thin API client. The API key (if the server requires one) lives in memory and,
// when the browser allows it, localStorage for this viewer only.
let apiKey = "";
try { apiKey = localStorage.getItem("neurodx.apiKey") || ""; } catch { /* storage blocked */ }

export function getKey() { return apiKey; }
export function setKey(k) {
  apiKey = k;
  try { localStorage.setItem("neurodx.apiKey", k); } catch { /* ignore */ }
}

async function request(path, opts = {}) {
  const headers = { ...(opts.headers || {}) };
  if (apiKey) headers["X-API-Key"] = apiKey;
  const r = await fetch(path, { ...opts, headers });
  if (!r.ok) {
    let detail = `${r.status} ${r.statusText}`;
    try { const j = await r.json(); detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* not json */ }
    throw new Error(detail);
  }
  return r;
}

export const api = {
  health: () => request("/health").then((r) => r.json()),
  ready: () => request("/ready").then((r) => r.json()),
  analyze: (form) => request("/analyze", { method: "POST", body: form }).then((r) => r.json()),
  session: (id) => request(`/sessions/${id}`).then((r) => r.json()),
  patientSessions: (pid) => request(`/patients/${encodeURIComponent(pid)}/sessions`).then((r) => r.json()),
  patientPolicy: (pid) => request(`/patients/${encodeURIComponent(pid)}/policy`).then((r) => r.json()),
  feedback: (id, body) =>
    request(`/sessions/${id}/feedback`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    }).then((r) => r.json()),
  drift: () => request("/monitoring/drift").then((r) => r.json()),
  // Reports need the API key header, so fetch them and open as a blob URL.
  async open(path) {
    const win = window.open("", "_blank");
    try {
      const r = await request(path, { redirect: "follow" });
      const url = URL.createObjectURL(await r.blob());
      if (win) win.location = url; else window.location = url;
    } catch (e) {
      if (win) win.close();
      throw e;
    }
  },
};
