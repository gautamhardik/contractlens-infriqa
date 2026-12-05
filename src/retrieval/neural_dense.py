"""Neural dense retrieval with NVIDIA NIM embeddings and an on-disk vector cache.

Replaces LSA (TF-IDF + SVD) as the dense half of hybrid retrieval when an
NVIDIA key is configured. Passage vectors are cached by SHA-256 of
(model, text), so restarts and re-indexing cost no API calls for unchanged
chunks. If the embedding API fails at index time the caller falls back to LSA.

Environment:
- NVIDIA_EMBED_MODEL   default nvidia/nemotron-3.5-embed-1b
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.models.chunk import RetrievalChunk
from src.retrieval.dense import BaseDenseRetriever

logger = logging.getLogger("contractlens.embeddings")

DEFAULT_EMBED_MODEL = "nvidia/nemotron-3.5-embed-1b"
ENDPOINT = "https://integrate.api.nvidia.com/v1/embeddings"


class EmbeddingUnavailableError(RuntimeError):
    pass


class NvidiaEmbeddingRetriever(BaseDenseRetriever):
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None,
                 cache_dir: Optional[Path] = None, batch_size: int = 32, timeout: float = 60.0):
        self.api_key = api_key or os.environ.get("NVIDIA_API_KEY", "")
        self.model = model or os.environ.get("NVIDIA_EMBED_MODEL", DEFAULT_EMBED_MODEL)
        from src.api.corpus_store import cache_dir as _cache_dir, state_dir, uploads_dir
        self.cache_dir = Path(cache_dir or _cache_dir())
        # With uploads present, vectors are also kept next to them: that directory is the
        # one mounted as a volume, so a redeploy does not re-embed uploaded contracts.
        self.durable_dir: Optional[Path] = None
        if cache_dir is None and uploads_dir().exists() and any(uploads_dir().glob("*.pdf")):
            self.durable_dir = state_dir()
        self.batch_size = batch_size
        self.timeout = timeout
        self.chunks: List[RetrievalChunk] = []
        self.matrix: Optional[np.ndarray] = None
        self._query_cache: Dict[str, np.ndarray] = {}

    # --- API ---------------------------------------------------------------
    def _embed(self, texts: List[str], input_type: str) -> np.ndarray:
        if not self.api_key:
            raise EmbeddingUnavailableError("NVIDIA_API_KEY not configured")
        payload = {"model": self.model, "input": texts, "input_type": input_type,
                   "encoding_format": "float", "truncate": "END"}
        req = urllib.request.Request(
            ENDPOINT, data=json.dumps(payload).encode("utf-8"), method="POST",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            self._metric(f"http_{e.code}", time.perf_counter() - t0)
            detail = e.read().decode("utf-8", errors="ignore")[:200]
            raise EmbeddingUnavailableError(f"HTTP {e.code}: {detail}") from e
        except Exception as e:
            self._metric("error", time.perf_counter() - t0)
            raise EmbeddingUnavailableError(f"{type(e).__name__}: {e}") from e
        self._metric("ok", time.perf_counter() - t0)
        vecs = [d["embedding"] for d in sorted(data["data"], key=lambda d: d.get("index", 0))]
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.where(norms == 0, 1.0, norms)

    def _metric(self, outcome: str, seconds: float) -> None:
        try:
            from src.api.observability import metrics
            metrics.inc("contractlens_embedding_calls_total", model=self.model, outcome=outcome)
            metrics.observe("contractlens_embedding_latency_seconds", seconds)
        except Exception:
            pass

    # --- cache -------------------------------------------------------------
    def _cache_file(self) -> Path:
        safe = self.model.replace("/", "_")
        return self.cache_dir / f"embeddings_{safe}.npz"

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}\n{text}".encode("utf-8")).hexdigest()[:32]

    def _cache_files(self) -> List[Path]:
        """Primary cache first, then the durable copy kept with the uploads (if any)."""
        files = [self._cache_file()]
        if self.durable_dir is not None:
            files.append(self.durable_dir / self._cache_file().name)
        return files

    def _load_cache(self) -> Dict[str, np.ndarray]:
        cache: Dict[str, np.ndarray] = {}
        for f in self._cache_files():
            if not f.exists():
                continue
            try:
                with np.load(f, allow_pickle=False) as z:
                    cache.update(zip(z["keys"].tolist(), z["vecs"]))
            except Exception as e:
                logger.warning("Ignoring unreadable embedding cache %s: %s", f, e)
        return cache

    def _save_cache(self, cache: Dict[str, np.ndarray]) -> None:
        if not cache:
            return
        keys = np.array(list(cache.keys()))
        vecs = np.stack(list(cache.values())).astype(np.float32)
        for f in self._cache_files():
            try:
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_suffix(".tmp.npz")
                np.savez(tmp, keys=keys, vecs=vecs)
                tmp.replace(f)
            except Exception as e:  # a read-only location must not fail indexing
                logger.warning("Could not write embedding cache %s: %s", f, e)

    def missing_count(self, chunks: List[RetrievalChunk]) -> int:
        """How many of these chunks still need an API call (0 = index() will be instant)."""
        cache = self._load_cache()
        return sum(1 for c in chunks if self._key(c.text) not in cache)

    # --- BaseDenseRetriever -----------------------------------------------
    def index(self, chunks: List[RetrievalChunk]) -> None:
        self.chunks = list(chunks)
        self._query_cache.clear()
        if not self.chunks:
            self.matrix = np.empty((0, 1), dtype=np.float32)
            return
        cache = self._load_cache()
        keys = [self._key(c.text) for c in self.chunks]
        missing = [i for i, k in enumerate(keys) if k not in cache]
        self.rejected_chunks = 0
        if missing:
            logger.info("Embedding %d new chunks with %s", len(missing), self.model)
            for start in range(0, len(missing), self.batch_size):
                idxs = missing[start:start + self.batch_size]
                try:
                    vecs = self._embed([self._clean(self.chunks[i].text) for i in idxs], "passage")
                    for i, v in zip(idxs, vecs):
                        cache[keys[i]] = v
                except EmbeddingUnavailableError as e:
                    if "422" not in str(e) and "400" not in str(e):
                        raise  # network / auth problem: let the caller fall back to LSA
                    # One input was refused (the provider's content filter flags some
                    # ordinary legal clauses). Embed the batch one by one instead.
                    for i in idxs:
                        cache[keys[i]] = self._embed_one_tolerant(self.chunks[i])
                if (start // self.batch_size) % 10 == 9:
                    self._save_cache(cache)  # keep progress if the process stops part-way
            self._save_cache(cache)
        self.matrix = np.stack([cache[k] for k in keys]).astype(np.float32)
        self.rejected_chunks = int(sum(1 for k in keys if not np.any(cache[k])))
        if self.rejected_chunks:
            logger.warning("%d chunks have no embedding (provider refused them); BM25 still covers them.", self.rejected_chunks)

    @staticmethod
    def _clean(text: str) -> str:
        t = " ".join((text or "").split())[:6000]
        return t or "."

    def _embed_one_tolerant(self, chunk: RetrievalChunk) -> np.ndarray:
        text = self._clean(chunk.text)
        try:
            return self._embed([text], "passage")[0]
        except EmbeddingUnavailableError:
            pass
        halves = [text[: len(text) // 2], text[len(text) // 2:]]
        vecs = []
        for h in halves:
            try:
                vecs.append(self._embed([h or "."], "passage")[0])
            except EmbeddingUnavailableError:
                continue
        if vecs:
            v = np.mean(vecs, axis=0)
            return (v / (np.linalg.norm(v) or 1.0)).astype(np.float32)
        try:
            from src.api.observability import metrics
            metrics.inc("contractlens_embedding_rejected_chunks_total")
        except Exception:
            pass
        dim = self.matrix.shape[1] if self.matrix is not None and self.matrix.ndim == 2 and self.matrix.shape[1] > 1 else 2048
        return np.zeros(dim, dtype=np.float32)  # cached, so it is not retried every start

    def _query_vec(self, query: str) -> np.ndarray:
        q = " ".join(query.split())
        if q not in self._query_cache:
            if len(self._query_cache) > 512:
                self._query_cache.clear()
            self._query_cache[q] = self._embed([q], "query")[0]
        return self._query_cache[q]

    def retrieve(self, query: str, top_k: int = 10,
                 filter_doc_ids: Optional[List[str]] = None) -> List[Tuple[RetrievalChunk, float]]:
        if not self.chunks or self.matrix is None or not query or not query.strip():
            return []
        try:
            qv = self._query_vec(query)
        except EmbeddingUnavailableError as e:
            logger.warning("Query embedding failed; dense retrieval skipped for this query: %s", e)
            return []
        scores = self.matrix @ qv
        allowed = set(filter_doc_ids) if filter_doc_ids else None
        order = np.argsort(-scores)
        out: List[Tuple[RetrievalChunk, float]] = []
        for i in order:
            c = self.chunks[int(i)]
            if allowed and c.document_id not in allowed:
                continue
            out.append((c, float(scores[int(i)])))
            if len(out) >= top_k:
                break
        return out
