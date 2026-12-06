export function Card({ title, right, children, className = "" }) {
  return (
    <section className={`bg-white border border-slate-200 rounded-lg ${className}`}>
      {(title || right) && (
        <div className="flex items-center px-4 py-2.5 border-b border-slate-100">
          <h2 className="text-sm font-semibold">{title}</h2>
          <div className="ml-auto">{right}</div>
        </div>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}

const TONES = {
  red: "bg-red-50 text-red-700 ring-red-200",
  amber: "bg-amber-50 text-amber-800 ring-amber-200",
  green: "bg-emerald-50 text-emerald-700 ring-emerald-200",
  slate: "bg-slate-100 text-slate-600 ring-slate-200",
  blue: "bg-sky-50 text-sky-800 ring-sky-200",
};

export function Badge({ tone = "slate", children }) {
  return <span className={`inline-flex items-center whitespace-nowrap shrink-0 px-2 py-0.5 rounded-full text-xs ring-1 ${TONES[tone]}`}>{children}</span>;
}

export const confidenceTone = (c) => ({ high: "red", moderate: "amber", low: "amber", none: "green" }[c] || "slate");
export const driftTone = (s) => ({ stable: "green", watch: "amber", drift: "red" }[s] || "slate");

export function Button({ variant = "primary", className = "", ...props }) {
  const v = variant === "primary"
    ? "bg-brand text-white hover:opacity-90 disabled:opacity-50"
    : "border border-slate-300 text-slate-700 hover:bg-slate-50 disabled:opacity-50";
  return <button className={`px-3 py-1.5 rounded-md text-sm ${v} ${className}`} {...props} />;
}

export function ErrorNote({ error }) {
  if (!error) return null;
  return <p className="text-sm text-red-700 bg-red-50 border border-red-200 rounded px-3 py-2">{error}</p>;
}

export function fmtTime(iso) {
  if (!iso) return "";
  try { return new Date(iso).toLocaleString(); } catch { return iso; }
}
