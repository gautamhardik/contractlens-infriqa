"""Corpus storage: data paths, parsed-document cache and per-document ingestion.

Startup used to re-parse every PDF on every boot (~90-250 s for 18 contracts).
PDF reconstruction is the expensive step, so parsed CanonicalDocuments are cached
as JSON keyed by the PDF's SHA-256, the assigned document id and the parser
version. Intelligence, obligations and events are cheap (<1 s for the corpus)
and are always recomputed, so extractor fixes apply without clearing the cache.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple

from src.ingestion.reconstructor import StructuralReconstructor
from src.ingestion.extractor import ContractIntelligenceExtractor
from src.ingestion.obligation_extractor import ObligationExtractor
from src.temporal.lifecycle import LifecycleEventEngine
from src.models.canonical import CanonicalDocument

logger = logging.getLogger("contractlens.corpus")

# Bump when reconstructor output changes so stale cache entries are ignored.
PARSER_CACHE_VERSION = "1"


def data_dir() -> Path:
    return Path(os.environ.get("CONTRACTLENS_DATA_DIR", "Data"))


def raw_dir() -> Path:
    return Path(os.environ.get("CONTRACTLENS_RAW_DIR", str(data_dir() / "raw")))


def uploads_dir() -> Path:
    return Path(os.environ.get("CONTRACTLENS_UPLOADS_DIR", str(data_dir() / "uploads")))


def cache_dir() -> Path:
    return Path(os.environ.get("CONTRACTLENS_CACHE_DIR", str(data_dir() / "cache")))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_source_pdfs(max_docs: Optional[int] = None) -> List[Path]:
    """Built-in corpus first (stable doc ids), then uploads; duplicates by content are skipped."""
    paths: List[Path] = []
    seen = set()
    for d in (raw_dir(), uploads_dir()):
        if not d.exists():
            continue
        # Sort by plain filename (case-sensitive) so document ids are identical on every
        # OS; Path sorting is case-insensitive on Windows and produced different ids.
        for p in sorted(d.glob("*.pdf"), key=lambda q: q.name):
            digest = sha256_file(p)
            if digest in seen:
                continue
            seen.add(digest)
            paths.append(p)
    return paths[:max_docs] if max_docs is not None else paths


@dataclass
class IngestedDocument:
    document: CanonicalDocument
    intelligence: Any
    obligations: List[Any] = field(default_factory=list)
    events: List[Any] = field(default_factory=list)
    source_path: Optional[Path] = None
    from_cache: bool = False


class CorpusIngestor:
    def __init__(self) -> None:
        self.reconstructor = StructuralReconstructor()
        self.extractor = ContractIntelligenceExtractor()
        self.obligation_extractor = ObligationExtractor()

    def _cache_path(self, digest: str) -> Path:
        return cache_dir() / f"{digest[:32]}_v{PARSER_CACHE_VERSION}.json"

    @staticmethod
    def _remap_doc_id(text: str, old_id: str, new_id: str) -> str:
        """Rewrite quoted ids (doc_NN and doc_NN_pXXX_bYY) when a cached parse is reused under a new id."""
        if old_id == new_id:
            return text
        return re.sub(rf'(?<=")({re.escape(old_id)})(?=["_])', new_id, text)

    def _read_cached(self, digest: str) -> Optional[str]:
        cp = self._cache_path(digest)
        if cp.exists():
            return cp.read_text(encoding="utf-8")
        legacy = sorted(cache_dir().glob(f"{digest[:32]}_doc_*_v{PARSER_CACHE_VERSION}.json"))  # pre-rename files
        if legacy:
            return legacy[0].read_text(encoding="utf-8")
        return None

    def reconstruct(self, path: Path, doc_id: str) -> Tuple[CanonicalDocument, bool]:
        digest = sha256_file(path)
        cached = self._read_cached(digest)
        if cached is not None:
            try:
                m = re.search(r'"document_id"\s*:\s*"([^"]+)"', cached)
                if m:
                    cached = self._remap_doc_id(cached, m.group(1), doc_id)
                return CanonicalDocument.model_validate_json(cached), True
            except Exception as exc:  # corrupt or incompatible cache entry: re-parse
                logger.warning("Ignoring unreadable parse cache for %s: %s", path.name, exc)
        doc = self.reconstructor.reconstruct_document(str(path), document_id=doc_id)
        try:
            cp = self._cache_path(digest)
            cp.parent.mkdir(parents=True, exist_ok=True)
            tmp = cp.with_suffix(".tmp")
            tmp.write_text(doc.model_dump_json(), encoding="utf-8")
            tmp.replace(cp)
        except Exception as exc:  # cache is an optimisation; never fail ingestion on it
            logger.warning("Could not write parse cache for %s: %s", path.name, exc)
        return doc, False

    def ingest(self, path: Path, doc_id: str) -> IngestedDocument:
        doc, from_cache = self.reconstruct(path, doc_id)
        intel = self.extractor.extract(doc)
        obs = self.obligation_extractor.extract_obligations(doc, intel)
        evts = LifecycleEventEngine.generate_lifecycle_events(doc, intel, obs)
        return IngestedDocument(doc, intel, obs, evts, source_path=path, from_cache=from_cache)
