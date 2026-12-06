"""Orchestrator Agent.

Phase 1:  Data Agent -> Analysis Agent ----------------------------------------> Diagnostics Agent
Phase 2:                    NLP Agent (notes) -> Knowledge Agent ---------------^
Phase 3:                                          Report Generator Agent (LLM) ---^
Phase 4: an adaptive policy picks (model, threshold, smoothing) per patient, and
         clinician feedback updates it via `apply_feedback`.
Every run is persisted to session memory.
"""
from __future__ import annotations

import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Union

from ..config import Settings, get_settings
from ..data.recording import EEGRecording, load_recording
from ..memory import SessionMemory, create_memory
from ..models import MODELS, load_model
from ..models.base import SeizureModel
from .analysis_agent import AnalysisAgent
from .base import Agent
from .data_agent import DataAgent
from .diagnostics_agent import DiagnosticsAgent
from .knowledge_agent import KnowledgeAgent, localize
from .nlp_agent import NLPAgent
from .report_agent import ReportGeneratorAgent


def build_knowledge_agent(settings: Settings) -> KnowledgeAgent:
    from ..knowledge import create_embedder, create_sources

    names = [n.strip() for n in settings.literature_sources.split(",") if n.strip()]
    sources = create_sources(names, cache_dir=settings.literature_cache,
                             email=settings.ncbi_email or None,
                             api_key=settings.ncbi_api_key or None,
                             local_corpus=Path(settings.literature_corpus) if settings.literature_corpus else None)
    embedder = create_embedder(settings.embedder, settings.embedder_model or None, settings.aws_region)
    return KnowledgeAgent(sources, embedder)


def build_report_agent(settings: Settings) -> ReportGeneratorAgent:
    from ..llm import create_llm

    model = settings.bedrock_model_id if settings.llm_provider == "bedrock" else settings.llm_model
    try:
        llm = create_llm(settings.llm_provider, model, settings.aws_region)
    except Exception as exc:  # missing SDK / config -> template writer, never a crash
        import logging
        logging.getLogger("neurodx.orchestrator").warning(
            "LLM provider '%s' unavailable (%s); using template writer", settings.llm_provider, exc)
        llm = None
    return ReportGeneratorAgent(llm)


class Orchestrator(Agent):
    name = "orchestrator"

    def __init__(self, settings: Optional[Settings] = None, model: Optional[SeizureModel] = None,
                 memory: Optional[SessionMemory] = None,
                 knowledge_agent: Optional[KnowledgeAgent] = None,
                 nlp_agent: Optional[NLPAgent] = None,
                 report_agent: Optional[ReportGeneratorAgent] = None):
        super().__init__()
        self.settings = settings or get_settings()
        self.model = model or load_model(self.settings.model_dir, self.settings.model_name)
        self.memory = memory or create_memory(self.settings)
        self.data_agent = DataAgent(self.settings.preprocess)
        self.analysis_agent = AnalysisAgent(self.model, self.settings.analysis)
        self.diagnostics_agent = DiagnosticsAgent(self.settings.report_dir,
                                                  pdf=self.settings.pdf_reports)
        self.nlp_agent = nlp_agent or NLPAgent(self.settings.nlp_backend, self.settings.ner_model)
        self.knowledge_agent = knowledge_agent or build_knowledge_agent(self.settings)
        self.report_agent = report_agent or build_report_agent(self.settings)
        from ..storage import create_store
        self.store = create_store(self.settings)
        self._sync_state_down()
        self.pool = self._model_pool()
        self.policy = self._build_policy() if self.settings.adaptive else None

    # ---- shared state on stateless hosts (Lambda / several containers) -------
    def _sync_state_down(self) -> None:
        if self.store.kind == "local":
            return
        try:
            self.store.sync_down("state", self.settings.policy_path.parent, max_files=5)
            if self.settings.monitoring:
                self.store.sync_down("monitoring", self.settings.monitoring_dir, max_files=100)
        except Exception as exc:
            self.log.warning("state sync from S3 failed: %s", exc)

    def _sync_up(self, path: Path, key: str) -> None:
        if self.store.kind != "local" and Path(path).exists():
            try:
                self.store.put_file(Path(path), key)
            except Exception as exc:
                self.log.warning("state upload %s failed: %s", key, exc)

    # ---- Phase 4 helpers -----------------------------------------------------
    def _model_pool(self) -> Dict[str, SeizureModel]:
        pool = {self.model.name: self.model}
        if not self.settings.adaptive:
            return pool
        names = [n.strip() for n in self.settings.policy_models.split(",") if n.strip()]
        if not names:
            d = self.settings.model_dir
            names = sorted(p.name for p in d.glob("*") if (p / "meta.json").exists()) if d.exists() else []
        for n in names:
            if n in pool or n not in MODELS:
                continue
            try:
                pool[n] = load_model(self.settings.model_dir, n)
            except Exception as exc:  # stale / incompatible model: skip, don't fail
                self.log.warning("policy: skipping model %s (%s)", n, exc)
        return pool

    def default_threshold(self) -> float:
        """Calibrated threshold saved with the model (if enabled), else the config value."""
        cal = (self.model.metrics or {}).get("calibrated_threshold")
        if self.settings.use_calibrated_threshold and cal is not None:
            return float(cal)
        return float(self.settings.analysis.threshold)

    def _build_policy(self):
        from ..adaptive import AdaptivePolicy, Arm, make_arms
        from ..adaptive.policy import DynamoDBPolicyStore

        a = self.settings.analysis
        thr = self.default_threshold()
        default = Arm(self.model.name, thr, int(a.smoothing_windows))
        grid = sorted({0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, round(thr, 2)})
        store = (DynamoDBPolicyStore(self.settings.policy_table, self.settings.aws_region)
                 if self.settings.policy_backend == "dynamodb" else None)
        return AdaptivePolicy(make_arms(self.pool, thresholds=grid), default, self.settings.policy_path,
                              mode=self.settings.policy_mode, store=store)

    def _predictor(self):
        if not hasattr(self, "_pred"):
            self._pred = None
            if self.settings.prediction:
                try:
                    from ..prediction import load_predictor
                    self._pred = load_predictor(self.settings.model_dir, self.settings.prediction_model)
                except FileNotFoundError:
                    pass
                except Exception as exc:
                    self.log.warning("seizure predictor unavailable: %s", exc)
        return self._pred

    def apply_feedback(self, session_id: str, feedback: Dict) -> Dict:
        """Record clinician feedback and update the adaptive policy."""
        from ..adaptive import (Feedback, FeedbackStore, counterfactual_rewards,
                                labels_from_feedback, load_probabilities)

        session = self.memory.get(session_id)
        if not session or session.get("status") != "completed":
            raise LookupError("no completed session with that id")
        events = session["findings"]["events"]
        fb = Feedback(session_id=session_id, **feedback)
        fb.validate(len(events))
        pos, neg, reviewed = labels_from_feedback(fb, events)
        result: Dict = {"session_id": session_id, "positives": pos, "negatives": neg,
                        "reviewed_all": reviewed}
        if self.policy is not None and session.get("probas_path") and Path(session["probas_path"]).exists():
            starts, win, good, raws = load_probabilities(session["probas_path"])
            scored = counterfactual_rewards(self.policy.arms, starts, win, good, raws, pos, neg,
                                            reviewed, self.settings.analysis,
                                            self.settings.reward_fp_weight,
                                            self.settings.reward_fn_weight)
            chosen = (session.get("policy") or {}).get("arm_key")
            self.policy.update(session["patient_id"], {k: v["reward"] for k, v in scored.items()},
                               session_id, chosen)
            self._sync_up(self.settings.policy_path, f"state/{self.settings.policy_path.name}")
            result["outcome_of_used_setting"] = scored.get(chosen)
            nxt = self.policy.select(session["patient_id"], self.pool)
            result["next_setting_for_patient"] = nxt
            result["arms_evaluated"] = len(scored)
        FeedbackStore(self.settings.feedback_path).add(fb, {"patient_id": session["patient_id"],
                                                            "outcome": result.get("outcome_of_used_setting")})
        session.setdefault("feedback", []).append({**fb.to_dict(),
                                                   "outcome": result.get("outcome_of_used_setting")})
        self.memory.save(session)
        return result

    def run(self, source: Union[EEGRecording, str, Path], patient_id: str = "anonymous",
            notes: Optional[str] = None, use_annotations: bool = True,
            literature: bool = True, narrative: bool = True,
            session_id: Optional[str] = None) -> Dict:
        """`session_id` continues a session created earlier (async jobs)."""
        existing = self.memory.get(session_id) if session_id else None
        session_id = session_id or uuid.uuid4().hex[:12]
        session: Dict = {
            "session_id": session_id, "patient_id": patient_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "running", "model": self.model.name, "steps": [],
            "model_version": (self.model.metrics or {}).get("version"),
            "has_notes": bool(notes and notes.strip()),
        }
        if existing:
            session["created_at"] = existing.get("created_at", session["created_at"])
            session["queued_at"] = existing.get("queued_at")
        self.memory.save(session)

        def step(name, fn, *a, **kw):
            t0 = time.perf_counter()
            out = fn(*a, **kw)
            session["steps"].append({"agent": name, "seconds": round(time.perf_counter() - t0, 3)})
            return out

        try:
            rec = source if isinstance(source, EEGRecording) else load_recording(source)
            session["recording_id"] = rec.recording_id
            seg = step("data_agent", self.data_agent, rec)
            if self.policy is not None:
                from ..adaptive import save_probabilities

                raws = {n: m.predict_proba(seg.X) for n, m in self.pool.items()} if len(seg) else {}
                decision = self.policy.select(patient_id, self.pool)
                arm = decision["arm"]
                session["policy"] = decision
                res = step("analysis_agent", self.analysis_agent, seg, arm["threshold"],
                           arm["smoothing"], raws.get(arm["model"]), self.pool[arm["model"]])
                out_dir = self.settings.report_dir / session_id
                out_dir.mkdir(parents=True, exist_ok=True)
                if raws:
                    session["probas_path"] = str(save_probabilities(
                        out_dir / "probabilities.npz", seg.starts, seg.window_sec, res.good, raws))
            else:
                res = step("analysis_agent", self.analysis_agent, seg, self.default_threshold())
            pred = self._predictor()
            prediction = None
            if pred is not None and len(seg):
                from ..prediction import predict_recording
                t0 = time.perf_counter()
                prediction = predict_recording(pred[0], seg, pred[1], rec.seizures or None)
                session["steps"].append({"agent": "prediction", "seconds": round(time.perf_counter() - t0, 3)})
            note_analysis = step("nlp_agent", self.nlp_agent, notes) if session["has_notes"] else None
            knowledge = None
            if literature:
                eeg_ctx = res.summary()
                eeg_ctx["impression"] = self.diagnostics_agent.impression(eeg_ctx)
                knowledge = step("knowledge_agent", self.knowledge_agent, eeg_ctx, note_analysis)
            self._monitor(session, seg, res)
            session["signal_path"] = self._save_signal(session_id, seg, res)
            truth = rec.seizures if (use_annotations and rec.seizures) else None
            story = None
            if narrative:
                pre = self.diagnostics_agent.build_findings(res, seg, truth, note_analysis, knowledge)
                loc = localize(res.events[0].top_channels) if res.events else None
                story = step("report_agent", self.report_agent, pre, pre.get("clinical_notes"),
                             pre.get("literature"), loc)
            report = step("diagnostics_agent", self.diagnostics_agent, res, seg,
                          session_id, patient_id, truth, note_analysis, knowledge, story,
                          session.get("policy"), prediction)
            session.update(status="completed", findings=report.findings,
                           report_html=str(report.html_path), report_json=str(report.json_path),
                           report_pdf=str(report.pdf_path) if report.pdf_path else None,
                           interactive_html=str(report.interactive_path) if report.interactive_path else None,
                           figures={k: str(v) for k, v in report.figures.items()})
            self._upload(session, source, report.html_path.parent)
        except Exception as exc:
            session.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            self.log.error("session %s failed\n%s", session_id, traceback.format_exc())
            self.memory.save(session)
            self._emit(session)
            raise
        self.memory.save(session)
        self._emit(session)
        return session

    def _save_signal(self, session_id: str, seg, res) -> Optional[str]:
        """Preprocessed EEG (float16) + probabilities for the browser EEG viewer."""
        if seg.signal is None:
            return None
        import numpy as np
        out = self.settings.report_dir / session_id
        out.mkdir(parents=True, exist_ok=True)
        path = out / "signal.npz"
        np.savez_compressed(path, signal=seg.signal.astype(np.float16), sfreq=seg.sfreq,
                            ch_names=np.array(seg.ch_names), starts=seg.starts,
                            window_sec=seg.window_sec, proba=res.proba.astype(np.float32),
                            threshold=res.threshold)
        return str(path)

    def _monitor(self, session: Dict, seg, res) -> None:
        if not self.settings.monitoring or not len(seg):
            return
        try:
            from ..monitoring import MonitoringStore, window_profile
            MonitoringStore(self.settings.monitoring_dir).add(
                session["session_id"], res.model_name, window_profile(seg.X[res.good], seg.sfreq, scale=seg.scale),
                res.raw_proba, session["created_at"])
            self._sync_up(self.settings.monitoring_dir / f"{session['session_id']}.npz",
                          f"monitoring/{session['session_id']}.npz")
        except Exception as exc:
            self.log.warning("monitoring sample failed: %s", exc)

    def _upload(self, session: Dict, source, report_dir: Path) -> None:
        if self.store.kind == "local":
            return
        sid, pid = session["session_id"], session["patient_id"]
        s3: Dict = {"reports": self.store.put_dir(report_dir, f"reports/{pid}/{sid}")}
        if not isinstance(source, EEGRecording) and Path(source).exists():
            s3["raw"] = self.store.put_file(Path(source), f"raw/{pid}/{sid}/{Path(source).name}")
        session["s3"] = s3

    def _emit(self, session: Dict) -> None:
        try:
            from ..observability import session_metrics
            session_metrics(session)
        except Exception as exc:  # metrics must never break a session
            self.log.warning("metrics emit failed: %s", exc)
