"""Text embedders for semantic ranking.

  tfidf               offline, no download (default fallback)
  sentence-transformer  local neural model, e.g. a PubMedBERT retrieval model
  bedrock             Amazon Titan Text Embeddings v2 via AWS Bedrock
"""
from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

import numpy as np

log = logging.getLogger("neurodx.knowledge")


def _l2(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


class Embedder(ABC):
    name = "embedder"

    def fit(self, corpus: Sequence[str]) -> "Embedder":
        """Corpus-dependent embedders (TF-IDF) fit here; neural ones ignore it."""
        return self

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class TfidfEmbedder(Embedder):
    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2),
                                   min_df=1)
        self._fitted = False

    def fit(self, corpus):
        self.vec.fit(list(corpus))
        self._fitted = True
        return self

    def embed(self, texts):
        if not self._fitted:
            self.fit(texts)
        return _l2(self.vec.transform(list(texts)).toarray().astype(np.float32))


class SentenceTransformerEmbedder(Embedder):
    name = "sentence-transformer"

    def __init__(self, model: str = "pritamdeka/S-PubMedBert-MS-MARCO"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)

    def embed(self, texts):
        return _l2(np.asarray(self.model.encode(list(texts), batch_size=16), dtype=np.float32))


class BedrockEmbedder(Embedder):
    name = "bedrock"

    def __init__(self, model_id: str = "amazon.titan-embed-text-v2:0", region: str = "us-east-1",
                 dimensions: int = 512):
        import boto3
        self.client = boto3.client("bedrock-runtime", region_name=region)
        self.model_id, self.dimensions = model_id, dimensions

    def embed(self, texts):
        vecs = []
        for t in texts:
            body = json.dumps({"inputText": t[:20000], "dimensions": self.dimensions,
                               "normalize": True})
            r = self.client.invoke_model(modelId=self.model_id, body=body,
                                         contentType="application/json", accept="application/json")
            vecs.append(json.loads(r["body"].read())["embedding"])
        return _l2(np.asarray(vecs, dtype=np.float32))


def create_embedder(name: str, model: Optional[str] = None, region: str = "us-east-1") -> Embedder:
    """Build the requested embedder, falling back to TF-IDF if it can't load."""
    try:
        if name == "sentence-transformer":
            return SentenceTransformerEmbedder(model) if model else SentenceTransformerEmbedder()
        if name == "bedrock":
            return BedrockEmbedder(model, region) if model else BedrockEmbedder(region=region)
    except Exception as exc:
        log.warning("embedder '%s' unavailable (%s); falling back to tfidf", name, exc)
    return TfidfEmbedder()


def cosine_rank(query: np.ndarray, docs: np.ndarray) -> np.ndarray:
    return docs @ query.ravel()


__all__: List[str] = ["Embedder", "TfidfEmbedder", "SentenceTransformerEmbedder",
                      "BedrockEmbedder", "create_embedder", "cosine_rank"]
