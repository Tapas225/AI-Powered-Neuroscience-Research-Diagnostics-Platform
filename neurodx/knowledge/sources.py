"""Literature sources: PubMed (NCBI E-utilities), arXiv, and a local JSONL corpus.

All network calls go through an injectable `http_get(url, params) -> bytes`
so they can be mocked in tests and cached on disk.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

log = logging.getLogger("neurodx.knowledge")

HttpGet = Callable[[str, Dict], bytes]


@dataclass
class Paper:
    id: str                    # "PMID:123" | "arXiv:2401.00001" | custom
    title: str
    abstract: str
    year: Optional[int] = None
    journal: str = ""
    authors: List[str] = field(default_factory=list)
    url: str = ""
    source: str = ""

    @property
    def text(self) -> str:
        return f"{self.title}. {self.abstract}"

    def citation(self) -> str:
        first = self.authors[0].split()[-1] if self.authors else "Anon"
        who = f"{first} et al." if len(self.authors) > 1 else f"{first}."
        year = f" ({self.year})." if self.year else ""
        journal = f" {self.journal.rstrip('.')}." if self.journal else ""
        return f"{who}{year} {self.title.rstrip('.')}.{journal}"

    def to_dict(self) -> Dict:
        return asdict(self)


def default_http_get(timeout: float = 15.0) -> HttpGet:
    def get(url: str, params: Dict) -> bytes:
        full = f"{url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(full, headers={"User-Agent": "neurodx/0.2 (research prototype)"})
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https hosts
            return r.read()
    return get


class CachedHttp:
    """Disk cache for GET responses (literature changes slowly; saves API quota)."""

    def __init__(self, inner: HttpGet, cache_dir: Optional[Path], ttl_days: float = 7.0):
        self.inner, self.ttl = inner, ttl_days * 86400
        self.dir = Path(cache_dir) if cache_dir else None
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    def __call__(self, url: str, params: Dict) -> bytes:
        if not self.dir:
            return self.inner(url, params)
        key = hashlib.sha256((url + json.dumps(params, sort_keys=True)).encode()).hexdigest()[:32]
        path = self.dir / f"{key}.bin"
        if path.exists() and time.time() - path.stat().st_mtime < self.ttl:
            return path.read_bytes()
        data = self.inner(url, params)
        path.write_bytes(data)
        return data


class LiteratureSource(ABC):
    name = "source"

    @abstractmethod
    def search(self, query: str, max_results: int = 10) -> List[Paper]: ...


class PubMedSource(LiteratureSource):
    name = "pubmed"
    BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

    def __init__(self, http_get: Optional[HttpGet] = None, email: Optional[str] = None,
                 api_key: Optional[str] = None, min_interval: Optional[float] = None):
        self.http = http_get or default_http_get()
        self.common = {"tool": "neurodx"}
        if email:
            self.common["email"] = email
        if api_key:
            self.common["api_key"] = api_key
        # NCBI: max 3 req/s without a key, 10 with one
        self.min_interval = min_interval if min_interval is not None else (0.11 if api_key else 0.34)
        self._last = 0.0

    def _get(self, endpoint: str, params: Dict) -> bytes:
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        return self.http(self.BASE + endpoint, {**params, **self.common})

    def search(self, query: str, max_results: int = 10) -> List[Paper]:
        raw = self._get("esearch.fcgi", {"db": "pubmed", "term": query, "retmax": max_results,
                                         "retmode": "json", "sort": "relevance"})
        ids = json.loads(raw)["esearchresult"].get("idlist", [])
        if not ids:
            return []
        xml = self._get("efetch.fcgi", {"db": "pubmed", "id": ",".join(ids), "retmode": "xml"})
        return self.parse_efetch(xml)

    @staticmethod
    def parse_efetch(xml: bytes) -> List[Paper]:
        root = ET.fromstring(xml)
        papers = []
        for art in root.iter("PubmedArticle"):
            pmid = art.findtext(".//MedlineCitation/PMID", default="").strip()
            a = art.find(".//MedlineCitation/Article")
            if a is None or not pmid:
                continue
            title = "".join(a.find("ArticleTitle").itertext()).strip() if a.find("ArticleTitle") is not None else ""
            parts = []
            for t in a.findall("Abstract/AbstractText"):
                txt = "".join(t.itertext()).strip()
                label = t.get("Label")
                parts.append(f"{label}: {txt}" if label else txt)
            year = a.findtext("Journal/JournalIssue/PubDate/Year") or \
                (a.findtext("Journal/JournalIssue/PubDate/MedlineDate") or "")[:4]
            authors = []
            for au in a.findall("AuthorList/Author"):
                last, fore = au.findtext("LastName"), au.findtext("ForeName") or au.findtext("Initials")
                if last:
                    authors.append(f"{fore} {last}" if fore else last)
            papers.append(Paper(
                id=f"PMID:{pmid}", title=title, abstract=" ".join(parts),
                year=int(year) if year and year.isdigit() else None,
                journal=a.findtext("Journal/ISOAbbreviation") or a.findtext("Journal/Title") or "",
                authors=authors, url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", source="pubmed"))
        return papers


class ArxivSource(LiteratureSource):
    name = "arxiv"
    URL = "https://export.arxiv.org/api/query"
    NS = {"a": "http://www.w3.org/2005/Atom"}

    def __init__(self, http_get: Optional[HttpGet] = None):
        self.http = http_get or default_http_get()

    def search(self, query: str, max_results: int = 10) -> List[Paper]:
        terms = " AND ".join(f'all:"{t.strip()}"' if " " in t.strip() else f"all:{t.strip()}"
                             for t in query.replace('"', "").split(" AND ") if t.strip())
        raw = self.http(self.URL, {"search_query": terms, "max_results": max_results,
                                   "sortBy": "relevance"})
        return self.parse_atom(raw)

    @classmethod
    def parse_atom(cls, raw: bytes) -> List[Paper]:
        root = ET.fromstring(raw)
        out = []
        for e in root.findall("a:entry", cls.NS):
            url = (e.findtext("a:id", default="", namespaces=cls.NS) or "").strip()
            aid = url.rsplit("/abs/", 1)[-1]
            pub = e.findtext("a:published", default="", namespaces=cls.NS)
            out.append(Paper(
                id=f"arXiv:{aid}",
                title=" ".join((e.findtext("a:title", default="", namespaces=cls.NS)).split()),
                abstract=" ".join((e.findtext("a:summary", default="", namespaces=cls.NS)).split()),
                year=int(pub[:4]) if pub[:4].isdigit() else None, journal="arXiv",
                authors=[a.findtext("a:name", default="", namespaces=cls.NS)
                         for a in e.findall("a:author", cls.NS)],
                url=url, source="arxiv"))
        return out


class LocalCorpusSource(LiteratureSource):
    """Your own literature as JSONL (one Paper dict per line). Offline and private;
    "search" returns every document and leaves ranking to the embedding step."""

    name = "local"

    def __init__(self, path: Path):
        self.papers = [Paper(**json.loads(line)) for line in Path(path).read_text().splitlines()
                       if line.strip()]

    def search(self, query: str, max_results: int = 10) -> List[Paper]:
        return list(self.papers)


def create_sources(names: List[str], cache_dir: Optional[Path] = None, email: Optional[str] = None,
                   api_key: Optional[str] = None, local_corpus: Optional[Path] = None,
                   http_get: Optional[HttpGet] = None) -> List[LiteratureSource]:
    http = CachedHttp(http_get or default_http_get(), cache_dir)
    out: List[LiteratureSource] = []
    for n in names:
        if n == "pubmed":
            out.append(PubMedSource(http, email=email, api_key=api_key))
        elif n == "arxiv":
            out.append(ArxivSource(http))
        elif n == "local":
            if not local_corpus:
                raise ValueError("local source needs a corpus path (NEURODX_LIT_CORPUS)")
            out.append(LocalCorpusSource(local_corpus))
        elif n:
            raise ValueError(f"Unknown literature source '{n}'")
    return out
