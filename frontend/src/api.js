// Thin API client. Credentials (API key or sign-in token) live in memory and, when
// the browser allows it, in localStorage for this viewer only.
const store = {
  get(k) { try { return localStorage.getItem(k) || ""; } catch { return ""; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* storage blocked */ } },
};
let apiKey = store.get("neurodx.apiKey");
let token = store.get("neurodx.token");

export function getKey() { return apiKey; }
export function setKey(k) { apiKey = k; store.set("neurodx.apiKey", k); }
export function getToken() { return token; }
export function setToken(t) { token = t.trim().replace(/^Bearer\s+/i, ""); store.set("neurodx.token", token); }

function authHeaders() {
  const h = {};
  if (token) h.Authorization = `Bearer ${token}`;
  if (apiKey) h["X-API-Key"] = apiKey;
  return h;
}

async function request(path, opts = {}) {
  const r = await fetch(path, { ...opts, headers: { ...authHeaders(), ...(opts.headers || {}) } });
  if (!r.ok) {
    let detail = `${r.status} ${r.statusText}`;
    try { const j = await r.json(); detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* not json */ }
    const err = new Error(detail);
    err.status = r.status;
    throw err;
  }
  return r;
}
const json = (p, o) => request(p, o).then((r) => r.json());
const post = (p, body) => json(p, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

// PUT a file straight to S3 with upload progress (fetch can't report progress).
function putWithProgress(url, file, headers, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", url);
    Object.entries(headers || {}).forEach(([k, v]) => xhr.setRequestHeader(k, v));
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress?.(e.loaded / e.total);
    xhr.onload = () => (xhr.status < 300 ? resolve() : reject(new Error(`upload failed: ${xhr.status}`)));
    xhr.onerror = () => reject(new Error("upload failed (network / CORS)"));
    xhr.send(file);
  });
}

export const api = {
  health: () => json("/health"),
  ready: () => json("/ready"),
  me: () => json("/me"),
  analyze: (form) => json("/analyze", { method: "POST", body: form }),
  session: (id) => json(`/sessions/${id}`),
  eeg: (id, start, duration) => json(`/sessions/${id}/eeg?start=${start}&duration=${duration}&max_points=2400`),
  patientSessions: (pid) => json(`/patients/${encodeURIComponent(pid)}/sessions`),
  patientPolicy: (pid) => json(`/patients/${encodeURIComponent(pid)}/policy`),
  feedback: (id, body) => post(`/sessions/${id}/feedback`, body),
  drift: () => json("/monitoring/drift"),
  audit: () => json("/audit?limit=100"),

  // Large files / serverless: presigned S3 upload -> async job -> poll.
  async analyzeAsync(file, fields, onStage) {
    onStage?.({ stage: "upload", progress: 0 });
    const up = await post("/uploads", { filename: file.name, patient_id: fields.patient_id });
    await putWithProgress(up.url, file, up.headers, (p) => onStage?.({ stage: "upload", progress: p }));
    const job = await post("/jobs", { s3_uri: up.s3_uri, ...fields });
    onStage?.({ stage: "queued", session_id: job.session_id });
    for (let i = 0; i < 600; i++) {                       // up to ~20 min
      await new Promise((r) => setTimeout(r, i < 10 ? 1000 : 2000));
      const s = await api.session(job.session_id);
      onStage?.({ stage: s.status, session_id: job.session_id });
      if (s.status === "completed") return s;
      if (s.status === "failed") throw new Error(s.error || "analysis failed");
    }
    throw new Error("timed out waiting for the analysis");
  },

  // Reports need auth headers, so fetch them and open as a blob URL.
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
