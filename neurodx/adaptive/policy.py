"""Adaptive analysis policy learned from clinician feedback.

Formulation: a contextual bandit. Each analysis is a one-step decision —
choose an *arm* (model, decision threshold, temporal smoothing) for a given
patient — followed by a reward from clinician feedback. (A multi-step MDP /
Stable-Baselines3 agent is not needed: one decision, one reward.)

Because every session stores the per-window probabilities of every candidate
model, feedback lets us score *all* arms counterfactually (full-information
feedback), not only the one that was used. Each arm keeps Beta posteriors:
one global and one per patient. The patient's estimate borrows strength from
the global one (hierarchical shrinkage), so new patients start from what was
learned on others and drift towards their own optimum as feedback arrives.

Selection: "greedy" (default, deterministic: highest posterior mean, ties go
to the configured default arm) or "thompson" (posterior sampling, for research
use when only the chosen arm gets feedback).
"""
from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class Arm:
    model: str
    threshold: float
    smoothing: int

    @property
    def key(self) -> str:
        return f"{self.model}|{self.threshold:.2f}|{self.smoothing}"

    @classmethod
    def from_key(cls, key: str) -> "Arm":
        m, t, s = key.split("|")
        return cls(m, float(t), int(s))

    def to_dict(self) -> Dict:
        return asdict(self)


def make_arms(models: Iterable[str], thresholds: Sequence[float] = (0.3, 0.4, 0.5, 0.6, 0.7),
              smoothings: Sequence[int] = (1, 3, 5)) -> List[Arm]:
    return [Arm(m, float(t), int(s)) for m, t, s in itertools.product(models, thresholds, smoothings)]


class FilePolicyStore:
    """Single JSON file. Fine for one process; use DynamoDBPolicyStore for several hosts."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else None
        self.stats: Dict[str, Dict[str, List[float]]] = {"global": {}}
        self.counts: Dict[str, int] = {"global": 0}
        self._history: List[Dict] = []
        if self.path and self.path.exists():
            d = json.loads(self.path.read_text())
            self.stats, self.counts, self._history = d["stats"], d["counts"], d.get("history", [])

    def scopes(self, names: Sequence[str]):
        return ({n: self.stats.get(n, {}) for n in names}, {n: self.counts.get(n, 0) for n in names})

    def add(self, scope: str, rewards: Dict[str, float]) -> None:
        table = self.stats.setdefault(scope, {})
        for key, r in rewards.items():
            s, f = table.get(key, [0.0, 0.0])
            table[key] = [s + float(r), f + 1.0 - float(r)]
        self.counts[scope] = self.counts.get(scope, 0) + 1

    def add_history(self, entry: Dict) -> None:
        self._history.append(entry)
        self._save()

    def history(self) -> List[Dict]:
        return self._history

    def _save(self):
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"stats": self.stats, "counts": self.counts,
                                       "history": self._history[-5000:]}, indent=1))
            tmp.replace(self.path)


class DynamoDBPolicyStore:
    """One item per scope (pk = "scope#global" / "scope#patient:<id>") whose
    per-arm success/failure sums are updated with DynamoDB's atomic ADD, so
    concurrent feedback from several hosts never overwrites each other.
    History entries are separate items (pk = "history#<ts>#<session>")."""

    def __init__(self, table: str, region: str, resource=None):
        if resource is None:
            import boto3
            resource = boto3.resource("dynamodb", region_name=region)
        self.table = resource.Table(table)

    @staticmethod
    def _dec(x):
        from decimal import Decimal
        return Decimal(str(round(float(x), 6)))

    def scopes(self, names: Sequence[str]):
        stats, counts = {}, {}
        for n in names:
            item = self.table.get_item(Key={"pk": f"scope#{n}"}).get("Item") or {}
            arms: Dict[str, List[float]] = {}
            for k, v in item.items():
                if k.startswith("s#"):
                    arms.setdefault(k[2:], [0.0, 0.0])[0] = float(v)
                elif k.startswith("f#"):
                    arms.setdefault(k[2:], [0.0, 0.0])[1] = float(v)
            stats[n], counts[n] = arms, int(item.get("n", 0))
        return stats, counts

    def add(self, scope: str, rewards: Dict[str, float]) -> None:
        names, values, parts = {"#n": "n"}, {":one": 1}, ["#n :one"]
        for i, (key, r) in enumerate(rewards.items()):
            names[f"#s{i}"], names[f"#f{i}"] = f"s#{key}", f"f#{key}"
            values[f":s{i}"], values[f":f{i}"] = self._dec(r), self._dec(1.0 - float(r))
            parts += [f"#s{i} :s{i}", f"#f{i} :f{i}"]
        self.table.update_item(Key={"pk": f"scope#{scope}"}, UpdateExpression="ADD " + ", ".join(parts),
                               ExpressionAttributeNames=names, ExpressionAttributeValues=values)

    def add_history(self, entry: Dict) -> None:
        import time as _t
        item = {"pk": f"history#{_t.time():.6f}#{entry.get('session_id', '')}",
                **{k: (self._dec(v) if isinstance(v, float) else v) for k, v in entry.items() if v is not None}}
        self.table.put_item(Item=item)

    def history(self, limit: int = 5000) -> List[Dict]:
        from boto3.dynamodb.conditions import Attr
        items, kw = [], {"FilterExpression": Attr("pk").begins_with("history#")}
        while True:
            r = self.table.scan(**kw)
            items += r.get("Items", [])
            if "LastEvaluatedKey" not in r or len(items) >= limit:
                break
            kw["ExclusiveStartKey"] = r["LastEvaluatedKey"]
        items.sort(key=lambda i: i["pk"])
        return [{k: (float(v) if hasattr(v, "as_tuple") else v) for k, v in i.items() if k != "pk"}
                for i in items[-limit:]]


class AdaptivePolicy:
    def __init__(self, arms: List[Arm], default: Arm, path: Optional[Path] = None,
                 mode: str = "greedy", global_weight: float = 0.3, seed: Optional[int] = None,
                 store=None):
        if default not in arms:
            arms = [default] + arms
        self.arms, self.default = arms, default
        self.mode, self.w = mode, global_weight
        self.rng = np.random.default_rng(seed)
        self.store = store or FilePolicyStore(path)
        self.path = getattr(self.store, "path", None)
        self._cache: Dict[str, Dict[str, List[float]]] = {}
        self._counts: Dict[str, int] = {}
        self._cached_for: object = object()      # sentinel: nothing loaded yet

    # ---- state ---------------------------------------------------------------
    def _refresh(self, patient_id: Optional[str]):
        names = ["global"] + ([f"patient:{patient_id}"] if patient_id else [])
        self._cache, self._counts = self.store.scopes(names)
        self._cached_for = patient_id

    @property
    def history(self) -> List[Dict]:
        return self.store.history()

    @property
    def counts(self) -> Dict[str, int]:
        return self._counts

    def _ab(self, scope: str, arm: Arm):
        return self._cache.get(scope, {}).get(arm.key, [0.0, 0.0])

    def posterior(self, arm: Arm, patient_id: Optional[str] = None):
        if self._cached_for != patient_id:
            self._refresh(patient_id)
        gs, gf = self._ab("global", arm)
        a, b = 1.0 + self.w * gs, 1.0 + self.w * gf
        if patient_id:
            ps, pf = self._ab(f"patient:{patient_id}", arm)
            a, b = a + ps, b + pf
        return a, b

    def mean(self, arm: Arm, patient_id: Optional[str] = None) -> float:
        a, b = self.posterior(arm, patient_id)
        return a / (a + b)

    # ---- decisions -----------------------------------------------------------
    def select(self, patient_id: Optional[str] = None,
               available_models: Optional[Iterable[str]] = None) -> Dict:
        self._refresh(patient_id)
        avail = set(available_models) if available_models is not None else None
        arms = [a for a in self.arms if avail is None or a.model in avail] or [self.default]
        if self.mode == "thompson":
            scores = {a: self.rng.beta(*self.posterior(a, patient_id)) for a in arms}
        else:
            scores = {a: self.mean(a, patient_id) for a in arms}
        best_score = max(scores.values())
        tied = [a for a in arms if scores[a] >= best_score - 1e-9]
        arm = self.default if self.default in tied else tied[0]
        n_p = self.counts.get(f"patient:{patient_id}", 0) if patient_id else 0
        n_g = self.counts.get("global", 0)
        if n_p:
            reason = f"personalised from {n_p} feedback session(s) for this patient"
        elif n_g:
            reason = f"learned from {n_g} feedback session(s) across patients"
        else:
            reason = "default settings (no feedback yet)"
        return {"arm": arm.to_dict(), "arm_key": arm.key, "mode": self.mode,
                "expected_reward": round(float(self.mean(arm, patient_id)), 4),
                "default_expected_reward": round(float(self.mean(self.default, patient_id)), 4),
                "patient_feedback": n_p, "global_feedback": n_g, "reason": reason,
                "is_default": arm == self.default}

    def update(self, patient_id: str, rewards: Dict[str, float], session_id: str = "",
               chosen: Optional[str] = None) -> None:
        """rewards: arm_key -> reward in [0, 1] (all arms that could be evaluated)."""
        for scope in ("global", f"patient:{patient_id}"):
            self.store.add(scope, rewards)
        self.store.add_history({"session_id": session_id, "patient_id": patient_id, "chosen": chosen,
                                "chosen_reward": rewards.get(chosen) if chosen else None,
                                "best_reward": max(rewards.values()) if rewards else None})
        self._refresh(patient_id)

    def leaderboard(self, patient_id: Optional[str] = None, top: int = 5) -> List[Dict]:
        self._refresh(patient_id)
        rows = [{"arm": a.to_dict(), "expected_reward": round(self.mean(a, patient_id), 4),
                 "evidence": round(sum(self._ab(f"patient:{patient_id}" if patient_id else "global", a)), 2)}
                for a in self.arms]
        return sorted(rows, key=lambda r: -r["expected_reward"])[:top]
