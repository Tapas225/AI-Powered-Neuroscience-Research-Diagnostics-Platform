"""Extractive summarisation (offline): pick the most informative sentences.

Score = mean TF-IDF weight of the sentence + bonus for asserted clinical
concepts; keep the top-k in original order.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .extract import Entity, split_sentences


def extractive_summary(text: str, entities: Sequence[Entity] = (), k: int = 3) -> str:
    sents = [s.strip() for _, s in split_sentences(text) if len(s.split()) >= 3]
    if len(sents) <= k:
        return " ".join(sents)
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    try:
        W = vec.fit_transform(sents)
    except ValueError:  # only stop words
        return " ".join(sents[:k])
    nnz = np.asarray((W > 0).sum(axis=1)).ravel()
    tfidf = np.asarray(W.sum(axis=1)).ravel() / np.sqrt(nnz + 1)   # mild length normalisation
    bonus = np.zeros(len(sents))
    bonus[0] += 0.3          # notes usually lead with the presenting problem
    all_sents = [s.strip() for _, s in split_sentences(text)]
    for e in entities:
        if e.asserted and e.sentence < len(all_sents):
            try:
                bonus[sents.index(all_sents[e.sentence])] += 0.15
            except ValueError:
                pass
    score = tfidf + bonus
    top: List[int] = sorted(np.argsort(score)[::-1][:k])
    return " ".join(sents[i] for i in top)
