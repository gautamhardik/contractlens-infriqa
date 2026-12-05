"""Corpus storage: data paths, parsed-document cache and per-document ingestion.

Startup used to re-parse every PDF on every boot (~90-250 s for 18 contracts).
PDF reconstruction is the expensive step, so parsed CanonicalDocuments are cached
as JSON keyed by the PDF's SHA-256, the assigned document id and the parser
version. Intelligence, obligations and events are cheap (<1 s for the corpus)
and are always recomputed, so extractor fixes apply without clearing the cache.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def state_dir() -> Path:
    """Durable state kept next to the uploads, so one mounted volume covers the uploaded
    PDFs, their parse/embedding caches and the corpus manifest."""
    return uploads_dir() / ".state"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_upload(path: Path) -> bool:
    try:
        return path.resolve().parent == uploads_dir().resolve()
    except OSError:
        return False


# --- Corpus manifest -----------------------------------------------------------
# Records what a restart cannot infer from the files alone: the order uploads were
# added in (document ids follow it) and which built-in contracts were removed.

def _manifest_path() -> Path:
    return state_dir() / "manifest.json"


def load_manifest() -> Dict[str, List[str]]:
    manifest: Dict[str, List[str]] = {"upload_order": [], "removed_builtin": [], "hidden_uploads": []}
    try:
        data = json.loads(_manifest_path().read_text(encoding="utf-8"))
        for key in manifest:
            if isinstance(data.get(key), list):
                manifest[key] = [str(v) for v in data[key]]
    except FileNotFoundError:
        pass
    except Exception as exc:
        logger.warning("Ignoring unreadable corpus manifest: %s", exc)
    return manifest


def _save_manifest(manifest: Dict[str, List[str]]) -> None:
    try:
        path = _manifest_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp.replace(path)
    except Exception as exc:  # the corpus still works; only restart ordering is affected
        logger.warning("Could not write corpus manifest: %s", exc)


def record_upload(filename: str) -> None:
    manifest = load_manifest()
    if filename not in manifest["upload_order"]:
        manifest["upload_order"].append(filename)
        _save_manifest(manifest)


def record_removal(path: Path) -> None:
    """Remember a removed contract so a restart does not bring it back."""
    manifest = load_manifest()
    if is_upload(path):
        manifest["upload_order"] = [n for n in manifest["upload_order"] if n != path.name]
    elif path.exists():
        digest = sha256_file(path)
        if digest not in manifest["removed_builtin"]:
            manifest["removed_builtin"].append(digest)
    _save_manifest(manifest)


def record_clear(paths: List[Path]) -> None:
    """Remember that every loaded contract was cleared. No file is deleted: built-in
    contracts are marked removed and uploads are marked hidden, so `restore_all` can
    bring everything back."""
    manifest = load_manifest()
    for path in paths:
        if is_upload(path):
            if path.name not in manifest["hidden_uploads"]:
                manifest["hidden_uploads"].append(path.name)
        elif path.exists():
            digest = sha256_file(path)
            if digest not in manifest["removed_builtin"]:
                manifest["removed_builtin"].append(digest)
    _save_manifest(manifest)


def restore_all() -> None:
    """Undo removals and clears: every built-in contract and kept upload loads again."""
    manifest = load_manifest()
    manifest["removed_builtin"] = []
    manifest["hidden_uploads"] = []
    _save_manifest(manifest)


def list_source_pdfs(max_docs: Optional[int] = None) -> List[Path]:
    """Built-in corpus first (stable doc ids), then uploads in the order they were added.

    Duplicates by content are skipped, and so are built-in contracts that were removed.
    """
    manifest = load_manifest()
    removed = set(manifest["removed_builtin"])
    hidden = set(manifest["hidden_uploads"])
    order = {name: i for i, name in enumerate(manifest["upload_order"])}
    paths: List[Path] = []
    seen = set()
    for d, builtin in ((raw_dir(), True), (uploads_dir(), False)):
        if not d.exists():
            continue
        # Sort by plain filename (case-sensitive) so document ids are identical on every
        # OS; Path sorting is case-insensitive on Windows and produced different ids.
        pdfs = sorted(d.glob("*.pdf"), key=lambda q: q.name)
        if not builtin:
            pdfs.sort(key=lambda q: order.get(q.name, len(order)))
        for p in pdfs:
            if not builtin and p.name in hidden:
                continue
            digest = sha256_file(p)
            if digest in seen or (builtin and digest in removed):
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

    def _cache_path(self, digest: str, base: Optional[Path] = None) -> Path:
        return (base or cache_dir()) / f"{digest[:32]}_v{PARSER_CACHE_VERSION}.json"

    @staticmethod
    def _remap_doc_id(text: str, old_id: str, new_id: str) -> str:
        """Rewrite quoted ids (doc_NN and doc_NN_pXXX_bYY) when a cached parse is reused under a new id."""
        if old_id == new_id:
            return text
        return re.sub(rf'(?<=")({re.escape(old_id)})(?=["_])', new_id, text)

    def _read_cached(self, digest: str) -> Optional[str]:
        for base in (cache_dir(), state_dir()):
            cp = self._cache_path(digest, base)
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
            # Parses of uploads are kept with the uploads so they survive a redeploy.
            cp = self._cache_path(digest, state_dir() if is_upload(path) else None)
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
