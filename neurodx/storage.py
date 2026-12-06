"""Artifact storage: raw uploads and report folders.

local (default) – files stay where the pipeline wrote them
s3              – also uploaded to S3 (NEURODX_S3_BUCKET); sessions record the
                  s3:// URIs and the API can hand out short-lived presigned links,
                  which is what makes stateless hosts (Lambda, Fargate) work.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

log = logging.getLogger("neurodx.storage")

_CONTENT_TYPES = {".html": "text/html", ".pdf": "application/pdf", ".png": "image/png",
                  ".json": "application/json", ".npz": "application/octet-stream",
                  ".edf": "application/octet-stream"}


class ArtifactStore:
    kind = "local"

    def put_file(self, path: Path, key: str) -> Optional[str]:
        return None

    def put_dir(self, directory: Path, prefix: str) -> Dict[str, str]:
        return {}

    def presign(self, uri: str, expires: int = 900) -> Optional[str]:
        return None

    def presign_upload(self, key: str, expires: int = 900) -> Optional[Dict]:
        return None

    def get_file(self, uri: str, path: Path) -> Optional[Path]:
        return None

    def sync_down(self, prefix: str, directory: Path, max_files: int = 200) -> int:
        return 0


class S3Store(ArtifactStore):
    kind = "s3"

    def __init__(self, bucket: str, region: str, prefix: str = "", client=None):
        if client is None:
            import boto3
            client = boto3.client("s3", region_name=region)
        self.s3, self.bucket, self.prefix = client, bucket, prefix.strip("/")

    def _key(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def put_file(self, path: Path, key: str) -> str:
        key = self._key(key)
        extra = {"ServerSideEncryption": "AES256",
                 "ContentType": _CONTENT_TYPES.get(Path(path).suffix.lower(), "application/octet-stream")}
        self.s3.upload_file(str(path), self.bucket, key, ExtraArgs=extra)
        return f"s3://{self.bucket}/{key}"

    def put_dir(self, directory: Path, prefix: str) -> Dict[str, str]:
        out = {}
        for p in sorted(Path(directory).iterdir()):
            if p.is_file():
                out[p.name] = self.put_file(p, f"{prefix.rstrip('/')}/{p.name}")
        return out

    def presign(self, uri: str, expires: int = 900) -> Optional[str]:
        if not uri or not uri.startswith(f"s3://{self.bucket}/"):
            return None
        key = uri[len(f"s3://{self.bucket}/"):]
        return self.s3.generate_presigned_url("get_object", Params={"Bucket": self.bucket, "Key": key},
                                              ExpiresIn=expires)

    def presign_upload(self, key: str, expires: int = 900) -> Dict:
        """Browser/CLI uploads large EDFs straight to S3 (API Gateway caps bodies at 10 MB)."""
        key = self._key(key)
        url = self.s3.generate_presigned_url(
            "put_object", Params={"Bucket": self.bucket, "Key": key,
                                  "ContentType": "application/octet-stream"}, ExpiresIn=expires)
        return {"url": url, "method": "PUT", "s3_uri": f"s3://{self.bucket}/{key}",
                "headers": {"Content-Type": "application/octet-stream"}, "expires_in": expires}

    def _split(self, uri: str):
        if not uri.startswith(f"s3://{self.bucket}/"):
            raise ValueError(f"{uri} is not in bucket {self.bucket}")
        return uri[len(f"s3://{self.bucket}/"):]

    def get_file(self, uri: str, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.s3.download_file(self.bucket, self._split(uri), str(path))
        return path

    def sync_down(self, prefix: str, directory: Path, max_files: int = 200) -> int:
        """Fetch the newest objects under prefix that aren't local yet (shared state on
        stateless hosts: adaptive policy, monitoring samples)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        objs = []
        for page in self.s3.get_paginator("list_objects_v2").paginate(
                Bucket=self.bucket, Prefix=self._key(prefix).rstrip("/") + "/"):
            objs += page.get("Contents", [])
        objs = sorted(objs, key=lambda o: o["LastModified"], reverse=True)[:max_files]
        n = 0
        for o in objs:
            target = directory / Path(o["Key"]).name
            if not target.exists() or target.stat().st_size != o["Size"]:
                self.s3.download_file(self.bucket, o["Key"], str(target))
                n += 1
        return n


def create_store(settings) -> ArtifactStore:
    if settings.s3_bucket:
        return S3Store(settings.s3_bucket, settings.aws_region, settings.s3_prefix)
    return ArtifactStore()
