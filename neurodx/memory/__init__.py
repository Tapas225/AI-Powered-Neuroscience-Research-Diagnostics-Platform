"""Session memory: stores every orchestrated run per patient.

Backends:
  local    – one JSON file per session under NEURODX_MEMORY_DIR (default)
  dynamodb – AWS DynamoDB table (pk=patient_id, sk=session_id); needs boto3
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional


class SessionMemory(ABC):
    @abstractmethod
    def save(self, session: Dict) -> None: ...

    @abstractmethod
    def get(self, session_id: str) -> Optional[Dict]: ...

    @abstractmethod
    def list_patient(self, patient_id: str) -> List[Dict]: ...


class LocalJSONMemory(SessionMemory):
    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        if not session_id.replace("-", "").isalnum():
            raise ValueError("invalid session id")
        return self.dir / f"{session_id}.json"

    def save(self, session: Dict) -> None:
        self._path(session["session_id"]).write_text(json.dumps(session, indent=2, default=float))

    def get(self, session_id: str) -> Optional[Dict]:
        try:
            p = self._path(session_id)
        except ValueError:
            return None
        return json.loads(p.read_text()) if p.exists() else None

    def list_patient(self, patient_id: str) -> List[Dict]:
        out = []
        for p in self.dir.glob("*.json"):
            s = json.loads(p.read_text())
            if s.get("patient_id") == patient_id:
                out.append(s)
        return sorted(out, key=lambda s: s.get("created_at", ""))


class DynamoDBMemory(SessionMemory):
    """Table schema: partition key `patient_id` (S), sort key `session_id` (S),
    plus a GSI `session_id-index` on `session_id` for direct lookups."""

    def __init__(self, table: str, region: str):
        try:
            import boto3
        except ImportError as exc:  # pragma: no cover
            raise ImportError("DynamoDB memory needs boto3: pip install 'neurodx[aws]'") from exc
        self.table = boto3.resource("dynamodb", region_name=region).Table(table)

    @staticmethod
    def _encode(obj: Dict) -> Dict:
        return json.loads(json.dumps(obj, default=float), parse_float=Decimal)

    @staticmethod
    def _decode(obj: Dict) -> Dict:
        return json.loads(json.dumps(obj, default=lambda d: float(d) if isinstance(d, Decimal) else str(d)))

    def save(self, session: Dict) -> None:
        self.table.put_item(Item=self._encode(session))

    def get(self, session_id: str) -> Optional[Dict]:
        from boto3.dynamodb.conditions import Key

        r = self.table.query(IndexName="session_id-index",
                             KeyConditionExpression=Key("session_id").eq(session_id))
        items = r.get("Items", [])
        return self._decode(items[0]) if items else None

    def list_patient(self, patient_id: str) -> List[Dict]:
        from boto3.dynamodb.conditions import Key

        r = self.table.query(KeyConditionExpression=Key("patient_id").eq(patient_id))
        return [self._decode(i) for i in r.get("Items", [])]


def create_memory(settings) -> SessionMemory:
    if settings.memory_backend == "dynamodb":
        return DynamoDBMemory(settings.dynamodb_table, settings.aws_region)
    return LocalJSONMemory(settings.memory_dir)


__all__ = ["SessionMemory", "LocalJSONMemory", "DynamoDBMemory", "create_memory"]
