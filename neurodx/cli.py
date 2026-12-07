"""Command line: `neurodx train | analyze | demo | serve | synth`."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import get_settings
from .models import MODELS

DEEP_DEFAULTS = {"epochs": 15}

# Fictional note used by the demo (not a real patient).
DEMO_NOTE = """HPI: 24-year-old female with a history of febrile seizures in childhood presents after a
witnessed generalized tonic-clonic seizure lasting 2 minutes. She reports an aura of deja vu
beforehand and bit her tongue. Postictal confusion for 20 minutes. Denies headache or fever.
No history of head trauma. Reports sleep deprivation this week.
Currently on levetiracetam 500 mg BID; lamotrigine was discontinued due to rash.
Family history of epilepsy (mother). Has 2 focal seizures per month.
Prior EEG: left temporal sharp waves, possible focal slowing. MRI suspicious for mesial temporal sclerosis."""


def cmd_train(args):
    from .training import train_model

    s = get_settings()
    if args.source == "synthetic":
        from .data import make_synthetic_cohort
        recs = make_synthetic_cohort(n_patients=args.patients, recordings_per_patient=2,
                                     duration_sec=args.duration)
    else:
        if not args.data_dir:
            sys.exit("--data-dir is required for --source chbmit")
        from .data.chbmit import load_chbmit
        recs = list(load_chbmit(args.data_dir, patients=args.chb_patients,
                                max_files_per_patient=args.max_files,
                                only_with_seizures=args.only_seizure_files, lazy=True))
        if not recs:
            sys.exit(f"No CHB-MIT recordings found under {args.data_dir}")
    params = {"epochs": args.epochs} if MODELS[args.model].family == "deep" and args.epochs else {}
    model = train_model(args.model, recs, Path(args.model_dir or s.model_dir),
                        config=s.preprocess, test_patients=args.test_patients, **params)
    print(json.dumps({"model": model.name, "saved_to": str(Path(args.model_dir or s.model_dir) / model.name),
                      "held_out": model.metrics["test"],
                      "test_patients": model.metrics["test_patients"]}, indent=2))


def cmd_analyze(args):
    from .agents.orchestrator import Orchestrator

    s = get_settings()
    if args.model:
        s.model_name = args.model
    if args.llm:
        s.llm_provider = args.llm
    notes = Path(args.notes).read_text() if args.notes else None
    session = Orchestrator(s).run(args.file, patient_id=args.patient, notes=notes,
                                  literature=not args.no_literature)
    _print_session(session)


def _print_session(session):
    f = session["findings"]
    print("\nEEG:", f["impression"])
    if "agreement" in f:
        print("     vs. annotations:", f["agreement"])
    if "clinical_notes" in f:
        n = f["clinical_notes"]
        print("Notes:", n["summary"])
        print("      symptoms:", ", ".join(n["symptoms"]) or "-",
              "| meds:", ", ".join(n["medications"]) or "-",
              "| negated:", ", ".join(n["negated"]) or "-")
    if "narrative" in f:
        n = f["narrative"]
        print(f"Narrative ({n['writer']}):", n["sections"]["clinical_summary"][:300])
        for w in n["warnings"][:3]:
            print("   check:", w)
    if "literature" in f:
        k = f["literature"]
        print(f"Literature: {k['status']} ({len(k['evidence'])} papers)")
        for ev in k["evidence"][:5]:
            print(f"   [{ev['relevance']:.2f}] {ev['citation']}")
        for err in k["errors"][:2]:
            print("   !", err[:160])
    print(f"Report: {session['report_html']}")
    if session.get("report_pdf"):
        print(f"PDF:    {session['report_pdf']}")
    if session.get("interactive_html"):
        print(f"Interactive: {session['interactive_html']}")


def cmd_synth(args):
    from .data import make_synthetic_recording
    from .data.recording import save_npz

    rec = make_synthetic_recording(duration_sec=args.duration, n_seizures=args.seizures,
                                   seed=args.seed, recording_id=Path(args.out).stem,
                                   seizure_gain=args.gain, preictal_sec=args.preictal)
    save_npz(rec, Path(args.out))
    print(f"wrote {args.out}  seizures={rec.seizures}")


def cmd_demo(args):
    """Train (if needed) on synthetic data, then run the full pipeline once."""
    from .agents.orchestrator import Orchestrator
    from .data import make_synthetic_cohort, make_synthetic_recording
    from .training import train_model

    s = get_settings()
    s.model_name = args.model
    if args.llm:
        s.llm_provider = args.llm
    if not (s.model_dir / args.model / "meta.json").exists():
        print(f"No trained '{args.model}' model found – training one on synthetic data…")
        params = {"epochs": 8} if MODELS[args.model].family == "deep" else {}
        train_model(args.model, make_synthetic_cohort(n_patients=6, duration_sec=600),
                    s.model_dir, s.preprocess, **params)
    rec = make_synthetic_recording(duration_sec=900, n_seizures=2, seed=args.seed,
                                   recording_id="demo_recording")
    session = Orchestrator(s).run(rec, patient_id="demo-patient",
                                  notes=None if args.no_notes else DEMO_NOTE,
                                  literature=not args.no_literature)
    _print_session(session)


def cmd_literature(args):
    """Search the configured sources directly (handy for testing connectivity)."""
    from .agents.orchestrator import build_knowledge_agent

    s = get_settings()
    if args.sources:
        s.literature_sources = args.sources
    agent = build_knowledge_agent(s)
    papers, _, errors = agent.retrieve([args.query])
    for p in papers[: args.n]:
        print(f"- {p.citation()} {p.url}")
    for e in errors:
        print("!", e)
    if not papers and not errors:
        print("no results")


def cmd_feedback(args):
    from .agents.orchestrator import Orchestrator

    def span(txt):
        a, b = txt.split(":")
        return {"onset_sec": float(a), "offset_sec": float(b)}
    events = [{"index": i, "label": "confirmed"} for i in args.confirm or []] + \
             [{"index": i, "label": "false_alarm"} for i in args.false_alarm or []]
    fb = {"verdict": args.verdict, "events": events, "missed": [span(m) for m in args.missed or []],
          "reviewed_all": args.reviewed_all, "reviewer": args.reviewer, "comment": args.comment}
    r = Orchestrator(get_settings()).apply_feedback(args.session, fb)
    print(json.dumps({k: r[k] for k in ("outcome_of_used_setting", "next_setting_for_patient")
                      if k in r}, indent=2))


def cmd_policy(args):
    from .agents.orchestrator import Orchestrator

    o = Orchestrator(get_settings())
    if o.policy is None:
        sys.exit("adaptive policy disabled (NEURODX_ADAPTIVE=0)")
    print(json.dumps({"next_setting": o.policy.select(args.patient, o.pool),
                      "top_settings": o.policy.leaderboard(args.patient)}, indent=2))


def cmd_demo_feedback(args):
    """Phase 4 demo: a patient whose seizures are subtler than the training
    data. A simulated clinician reviews each session; the policy adapts."""
    from .adaptive.simulate import simulated_feedback
    from .agents.orchestrator import Orchestrator
    from .data import make_synthetic_cohort, make_synthetic_recording
    from .training import train_model

    s = get_settings()
    s.model_name = "rf"
    s.policy_path = s.policy_path.with_name("policy_demo.json")
    if s.policy_path.exists():
        s.policy_path.unlink()
    if not (s.model_dir / "rf" / "meta.json").exists():
        print("Training a Random Forest on synthetic data first…")
        train_model("rf", make_synthetic_cohort(n_patients=6, duration_sec=600), s.model_dir, s.preprocess)
    orch = Orchestrator(s)
    patient = "subtle-01"
    print(f"\nPatient {patient}: seizures ~{args.gain:.0f} µV (training data ~180 µV)\n")
    print(f"{'session':>7}  {'setting (model/thr/smooth)':<28} {'found':>6} {'false':>6}  score  note")
    for k in range(args.sessions):
        rec = make_synthetic_recording(duration_sec=600, n_seizures=2, seed=100 + k,
                                       seizure_gain=args.gain, recording_id=f"{patient}_{k:02d}")
        sess = orch.run(rec, patient_id=patient, literature=False, narrative=False)
        events = sess["findings"]["events"]
        r = orch.apply_feedback(sess["session_id"], simulated_feedback(events, rec.seizures))
        o, a = r["outcome_of_used_setting"], sess["policy"]["arm"]
        setting = f"{a['model']}/{a['threshold']:.2f}/{a['smoothing']}"
        found = sum(any(min(t[1], e["offset_sec"]) > max(t[0], e["onset_sec"]) for e in events)
                    for t in rec.seizures)
        print(f"{k + 1:>7}  {setting:<28} {found}/{len(rec.seizures):<4} {o['fp']:>6}  "
              f"{o['reward']:.2f}   {sess['policy']['reason']}")
    nxt = orch.policy.select(patient, orch.pool)["arm"]
    print(f"\nNext session for {patient} will use threshold {nxt['threshold']:.2f}, "
          f"smoothing {nxt['smoothing']} (default 0.50 / 3).")
    print(f"Last report: {sess['report_html']}")


def cmd_select_model(args):
    from .curriculum import successive_halving
    from .training import build_dataset

    s = get_settings()
    if args.source == "synthetic":
        from .data import make_synthetic_cohort
        recs = make_synthetic_cohort(n_patients=args.patients, recordings_per_patient=1, duration_sec=300)
    else:
        from .data.chbmit import load_chbmit
        recs = list(load_chbmit(args.data_dir, patients=args.chb_patients,
                                max_files_per_patient=args.max_files, only_with_seizures=True))
    r = successive_halving(build_dataset(recs, s.preprocess), val_patients=args.val_patients)
    out = s.model_dir.parent / "model_selection.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=2, default=float))
    print(json.dumps({k: r[k] for k in ("best", "compute_vs_full_search", "validation_patients")},
                     indent=2, default=float))
    print(f"Leaderboard: {out}")


def cmd_drift(args):
    from .monitoring import MonitoringStore, drift_report, emit_drift_metrics, save_report

    s = get_settings()
    name = args.model or s.model_name
    hist = None
    if s.policy_path.exists():
        hist = json.loads(s.policy_path.read_text()).get("history")
    rep = drift_report(s.model_dir / name / "reference_profile.npz", MonitoringStore(s.monitoring_dir),
                       name, args.sessions, hist)
    emit_drift_metrics(rep)
    out = save_report(rep, s.monitoring_dir.parent / "drift_report.json")
    summary = {k: rep.get(k) for k in ("status", "max_psi", "sessions", "windows", "message", "outcomes")
               if rep.get(k) is not None}
    if "features" in rep:
        summary["drifting_features"] = [k for k, v in rep["features"].items() if v["status"] != "stable"]
    print(json.dumps(summary, indent=2))
    print(f"Full report: {out}")


def _load_recs(args, **synthetic_kw):
    if args.source == "synthetic":
        from .data import make_synthetic_cohort
        return make_synthetic_cohort(n_patients=args.patients, recordings_per_patient=2, **synthetic_kw)
    if not args.data_dir:
        sys.exit("--data-dir is required for --source chbmit")
    from .data.chbmit import load_chbmit
    recs = list(load_chbmit(args.data_dir, patients=args.chb_patients, max_files_per_patient=args.max_files,
                            lazy=True))
    if not recs:
        sys.exit(f"No CHB-MIT recordings found under {args.data_dir}")
    return recs


def cmd_benchmark(args):
    from .evaluation import benchmark_table, lopo_benchmark

    s = get_settings()
    recs = _load_recs(args, duration_sec=600, gain_range=(22, 180) if args.hard else None)
    params = {m: {"epochs": args.epochs} for m in args.models if MODELS[m].family == "deep" and args.epochs}
    if all(MODELS[m].family == "classical" for m in args.models):
        # fast path: features computed once per recording (parallel, cached on disk)
        from .evaluation import lopo_benchmark_cached
        from .feature_cache import build_cache
        cached = build_cache(recs, args.cache_dir or (s.model_dir.parent / "feature_cache"), s.preprocess,
                             workers=args.workers)
        ck = Path(args.cache_dir or (s.model_dir.parent / "feature_cache")) / "lopo_checkpoint.json"
        rep = lopo_benchmark_cached(cached, args.models, params, s.analysis, max_folds=args.max_folds,
                                    checkpoint=str(ck))
    else:
        rep = lopo_benchmark(recs, args.models, params, s.preprocess, s.analysis, max_folds=args.max_folds)
    out = s.model_dir.parent / "benchmark"
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(rep, indent=2, default=float))
    table = benchmark_table(rep)
    (out / "benchmark.md").write_text(f"# NeuroDx benchmark\n\n{rep['protocol']}; patients: "
                                      f"{', '.join(rep['patients'])}\n\n{table}\n")
    print(table)
    print(f"\nSaved: {out / 'benchmark.json'}, {out / 'benchmark.md'}")


def cmd_train_predictor(args):
    from .prediction import PredictionConfig, train_predictor

    s = get_settings()
    cfg = PredictionConfig(sph_sec=args.sph, sop_sec=args.sop, interictal_gap_sec=args.gap,
                           smoothing_sec=args.smoothing, threshold=args.threshold)
    recs = _load_recs(args, duration_sec=1800, preictal_sec=args.sop + args.sph) \
        if args.source == "synthetic" else _load_recs(args)
    params = {"epochs": args.epochs} if MODELS[args.model].family == "deep" and args.epochs else {}
    m = train_predictor(args.model, recs, s.model_dir, s.preprocess, cfg, args.test_patients, **params)
    print(json.dumps({"saved_to": str(s.model_dir / "prediction" / m.name),
                      "held_out_alarms": m.metrics["test_alarms"],
                      "held_out_windows": m.metrics["test_windows"]}, indent=2, default=float))
    a = m.metrics["test_alarms"]
    if a.get("sensitivity", 0) <= a.get("chance_sensitivity", 0) + 0.1:
        print("\nWarning: sensitivity is not clearly above chance for this alarm rate.")


def cmd_predict_patient(args):
    """Patient-specific prediction, leave-one-seizure-out, on CHB-MIT timelines."""
    from .data.chbmit import load_chbmit
    from .feature_cache import build_cache
    from .prediction import PredictionConfig
    from .prediction_patient import build_timeline, patient_lso

    s = get_settings()
    cfg = PredictionConfig(sph_sec=args.sph, sop_sec=args.sop, smoothing_sec=args.smoothing,
                           threshold=args.threshold, interictal_gap_sec=args.gap)
    results = []
    for pid in args.patients:
        recs = list(load_chbmit(args.data_dir, patients=[pid], lazy=True))
        cached = build_cache(recs, args.cache_dir or (s.model_dir.parent / "feature_cache"), s.preprocess,
                             workers=args.workers)
        tl = build_timeline(cached, Path(args.data_dir) / pid / f"{pid}-summary.txt")
        r = patient_lso(tl, cfg, args.model, lead_gap_sec=args.lead_gap, interictal_gap_sec=args.gap)
        results.append(r)
        if r["status"] == "ok":
            print(f"{pid}: {r['predicted']}/{r['evaluated_seizures']} seizures predicted, "
                  f"{r['fpr_per_hour']:.2f} FA/h over {r['interictal_hours']:.1f} h, chance {r['chance_sensitivity']:.2f}, "
                  f"p={r['p_value_vs_chance']:.3f}, window AUROC {r['window_auroc']:.2f}")
        else:
            print(f"{pid}: {r['status']} ({r})")
    out = s.model_dir.parent / "prediction_patient_specific.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=float))
    print(f"Saved: {out}")


def cmd_serve(args):
    import uvicorn
    uvicorn.run("neurodx.api.app:app", host=args.host, port=args.port, reload=args.reload)


def main(argv=None):
    p = argparse.ArgumentParser(prog="neurodx", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train a seizure detector")
    t.add_argument("--model", choices=sorted(MODELS), default="rf")
    t.add_argument("--source", choices=["synthetic", "chbmit"], default="synthetic")
    t.add_argument("--data-dir", help="CHB-MIT root (contains chb01/, chb02/ …)")
    t.add_argument("--chb-patients", nargs="*", help="e.g. chb01 chb02 chb03")
    t.add_argument("--test-patients", nargs="*", help="patients held out for evaluation")
    t.add_argument("--max-files", type=int, help="max EDF files per patient")
    t.add_argument("--only-seizure-files", action="store_true")
    t.add_argument("--patients", type=int, default=6, help="synthetic: number of patients")
    t.add_argument("--duration", type=float, default=600, help="synthetic: seconds per recording")
    t.add_argument("--epochs", type=int, help="deep models: training epochs")
    t.add_argument("--model-dir")
    t.set_defaults(func=cmd_train)

    a = sub.add_parser("analyze", help="run the full pipeline on one recording")
    a.add_argument("file", help=".edf or .npz")
    a.add_argument("--patient", default="anonymous")
    a.add_argument("--model", choices=sorted(MODELS))
    a.add_argument("--notes", help="text file with clinical notes")
    a.add_argument("--no-literature", action="store_true", help="skip PubMed/arXiv search")
    a.add_argument("--llm", choices=["template", "anthropic", "bedrock"],
                   help="report writer (default: NEURODX_LLM or template)")
    a.set_defaults(func=cmd_analyze)

    lit = sub.add_parser("literature", help="search literature sources directly")
    lit.add_argument("query")
    lit.add_argument("--sources", help="comma-separated, e.g. pubmed,arxiv")
    lit.add_argument("-n", type=int, default=10)
    lit.set_defaults(func=cmd_literature)

    d = sub.add_parser("demo", help="end-to-end demo on synthetic EEG")
    d.add_argument("--model", choices=sorted(MODELS), default="rf")
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--no-notes", action="store_true", help="EEG only (Phase 1 flow)")
    d.add_argument("--no-literature", action="store_true")
    d.add_argument("--llm", choices=["template", "anthropic", "bedrock"])
    d.set_defaults(func=cmd_demo)

    g = sub.add_parser("synth", help="write a synthetic EEG .npz for testing uploads")
    g.add_argument("out")
    g.add_argument("--duration", type=float, default=600)
    g.add_argument("--seizures", type=int, default=1)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--gain", type=float, default=180.0, help="seizure amplitude (µV)")
    g.add_argument("--preictal", type=float, default=0.0, help="seconds of synthetic pre-ictal signature")
    g.set_defaults(func=cmd_synth)

    fbp = sub.add_parser("feedback", help="give clinician feedback on a session (Phase 4)")
    fbp.add_argument("session")
    fbp.add_argument("--verdict", choices=["agree", "disagree", "partial"], default="partial")
    fbp.add_argument("--confirm", type=int, nargs="*", help="event numbers that are real seizures")
    fbp.add_argument("--false-alarm", type=int, nargs="*", help="event numbers that are false alarms")
    fbp.add_argument("--missed", nargs="*", help="missed seizures as onset:offset seconds, e.g. 300:340")
    fbp.add_argument("--reviewed-all", action="store_true", help="whole recording was reviewed")
    fbp.add_argument("--reviewer", default="")
    fbp.add_argument("--comment", default="")
    fbp.set_defaults(func=cmd_feedback)

    pol = sub.add_parser("policy", help="show the learned analysis setting for a patient")
    pol.add_argument("patient")
    pol.set_defaults(func=cmd_policy)

    df = sub.add_parser("demo-feedback", help="Phase 4 demo: policy adapts to clinician feedback")
    df.add_argument("--sessions", type=int, default=6)
    df.add_argument("--gain", type=float, default=26.0, help="seizure amplitude of the demo patient")
    df.set_defaults(func=cmd_demo_feedback)

    sm = sub.add_parser("select-model", help="curriculum / successive-halving model selection")
    sm.add_argument("--source", choices=["synthetic", "chbmit"], default="synthetic")
    sm.add_argument("--data-dir")
    sm.add_argument("--chb-patients", nargs="*")
    sm.add_argument("--val-patients", nargs="*")
    sm.add_argument("--max-files", type=int)
    sm.add_argument("--patients", type=int, default=5)
    sm.set_defaults(func=cmd_select_model)

    dr = sub.add_parser("drift", help="data / prediction drift vs training + feedback outcomes")
    dr.add_argument("--model")
    dr.add_argument("--sessions", type=int, default=50)
    dr.set_defaults(func=cmd_drift)

    bm = sub.add_parser("benchmark", help="leave-one-patient-out benchmark with event-level metrics")
    bm.add_argument("--models", nargs="+", default=["rf", "svm", "eegnet"], choices=sorted(MODELS))
    bm.add_argument("--source", choices=["synthetic", "chbmit"], default="synthetic")
    bm.add_argument("--data-dir")
    bm.add_argument("--chb-patients", nargs="*")
    bm.add_argument("--max-files", type=int)
    bm.add_argument("--max-folds", type=int, help="limit folds (patients held out) for a quick run")
    bm.add_argument("--patients", type=int, default=5, help="synthetic: number of patients")
    bm.add_argument("--hard", action="store_true", help="synthetic: seizure amplitude varies by patient")
    bm.add_argument("--epochs", type=int, help="deep models: epochs")
    bm.add_argument("--workers", type=int, default=2, help="parallel feature extraction (classical models)")
    bm.add_argument("--cache-dir", help="feature cache location (default artifacts/feature_cache)")
    bm.set_defaults(func=cmd_benchmark)

    tp = sub.add_parser("train-predictor", help="train a seizure *prediction* model (pre-ictal vs inter-ictal)")
    tp.add_argument("--model", choices=sorted(MODELS), default="rf")
    tp.add_argument("--source", choices=["synthetic", "chbmit"], default="synthetic")
    tp.add_argument("--data-dir")
    tp.add_argument("--chb-patients", nargs="*")
    tp.add_argument("--test-patients", nargs="*")
    tp.add_argument("--max-files", type=int)
    tp.add_argument("--patients", type=int, default=4)
    tp.add_argument("--sph", type=float, default=300.0, help="prediction horizon, s")
    tp.add_argument("--sop", type=float, default=1800.0, help="occurrence period, s")
    tp.add_argument("--gap", type=float, default=3600.0, help="inter-ictal distance from seizures, s")
    tp.add_argument("--smoothing", type=float, default=300.0, help="risk moving-average, s")
    tp.add_argument("--threshold", type=float, default=0.5)
    tp.add_argument("--epochs", type=int)
    tp.set_defaults(func=cmd_train_predictor)

    pp = sub.add_parser("predict-patient", help="patient-specific seizure prediction (leave-one-seizure-out)")
    pp.add_argument("--data-dir", required=True)
    pp.add_argument("--patients", nargs="+", required=True)
    pp.add_argument("--model", choices=["rf", "svm"], default="rf")
    pp.add_argument("--sph", type=float, default=300.0)
    pp.add_argument("--sop", type=float, default=1800.0)
    pp.add_argument("--gap", type=float, default=3600.0, help="inter-ictal distance from any seizure, s")
    pp.add_argument("--lead-gap", type=float, default=3600.0, help="seizure-free time before a leading seizure, s")
    pp.add_argument("--smoothing", type=float, default=300.0)
    pp.add_argument("--threshold", type=float, default=0.5)
    pp.add_argument("--workers", type=int, default=2)
    pp.add_argument("--cache-dir")
    pp.set_defaults(func=cmd_predict_patient)

    sv = sub.add_parser("serve", help="start the API server")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--reload", action="store_true")
    sv.set_defaults(func=cmd_serve)

    args = p.parse_args(argv)
    from .observability import configure_logging
    configure_logging("INFO" if args.verbose else "WARNING")
    args.func(args)


if __name__ == "__main__":
    main()
