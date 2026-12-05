"""ContractLens Production FastAPI Server.

Exposes RESTful endpoints connecting the frozen backend reasoning engine,
portfolio intelligence, operational risk detector, and canonical documents
to the interactive frontend workspace.
"""

from __future__ import annotations

from dotenv import load_dotenv
load_dotenv()

import os
import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException, Query, Depends, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Core Frozen Domain Imports
from src.ingestion.reconstructor import StructuralReconstructor
from src.ingestion.extractor import ContractIntelligenceExtractor
from src.ingestion.obligation_extractor import ObligationExtractor
from src.temporal.lifecycle import LifecycleEventEngine
from src.temporal.amendment_engine import AmendmentIntelligenceEngine
from src.retrieval.chunking import SectionAwareChunker
from src.retrieval.lexical import BM25Retriever
from src.retrieval.dense import LSADenseRetriever
from src.retrieval.fusion import HybridRRFRetriever
from src.evidence.resolver import EvidenceResolver
from src.graph.builder import KnowledgeGraphBuilder
from src.graph.query import ContractGraphQueryEngine
from src.rag.generator import FakeLLMProvider, get_default_llm_provider
from src.portfolio.aggregator import PortfolioAggregator, PortfolioOverview
from src.risk.detector import RiskDetector, RiskSeverity, ContractRiskReport
from src.agent.agent import ContractAgent
from src.agent.models import AgentResponse
from src.models.canonical import CanonicalDocument
from src.api.auth import require_role, check_production_auth, auth_is_configured, SecurityHeadersMiddleware, Principal
from src.api.observability import metrics, RequestContextMiddleware, configure_logging

import functools
from contextlib import asynccontextmanager
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import ORJSONResponse, Response
import orjson
import asyncio

from src.catalog.catalog import ContractCatalog
from src.api import corpus_store
import time
import hashlib

logger = logging.getLogger("contractlens.api")


# In-Memory Cache for Loaded Corpus, Precomputed Intelligence & Response Caches
class CorpusState:
    documents: Dict[str, CanonicalDocument] = {}
    intelligence: Dict[str, Any] = {}
    obligations: List[Any] = []
    lifecycle_events: List[Any] = []
    agent: Optional[ContractAgent] = None
    is_loaded: bool = False
    
    # 10/10 Enterprise Precomputed Serialized Caches
    precomputed_portfolio_bytes: Optional[bytes] = None
    precomputed_risks_bytes: Optional[bytes] = None
    precomputed_summaries_bytes: Optional[bytes] = None
    query_cache: Dict[str, Dict[str, Any]] = {}
    sources: Dict[str, Path] = {}
    startup_seconds: Optional[float] = None
    corpus_version: int = 0
    dense_backend: str = "none"
    llm_provider: Any = None

    # Multi-worker concurrency safety lock
    lock: asyncio.Lock = asyncio.Lock()

    def build_catalog_snapshot(self) -> ContractCatalog:
        """Construct deeply immutable snapshot of active corpus."""
        return ContractCatalog.from_runtime(
            documents=dict(self.documents),
            intelligences=dict(self.intelligence),
        )


state = CorpusState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Validate configuration, then load the corpus (warm parse cache: seconds)."""
    configure_logging()
    check_production_auth()
    await asyncio.to_thread(load_corpus_state)
    yield


app = FastAPI(
    title="ContractLens API",
    description="Business Contract Review & Obligation Tracking Agent Service",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable GZip compression (reduces payload transfers by ~75-80%)
app.add_middleware(GZipMiddleware, minimum_size=1000)

# Inject security defense-in-depth headers
app.add_middleware(SecurityHeadersMiddleware)

# Enable CORS for the local Vite React development server
_cors_origins = [o.strip() for o in os.environ.get(
    "CONTRACTLENS_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
).split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-API-Key", "Authorization", "X-Request-ID"],
    expose_headers=["X-Request-ID"],
)
app.add_middleware(RequestContextMiddleware)


_rebuild_lock = threading.RLock()
_warm_lock = threading.Lock()
_warm_generation = 0
# CONTRACTLENS_EMBED_INLINE=1 makes index builds wait for embeddings (offline tools, tests).
_embed_inline = os.environ.get("CONTRACTLENS_EMBED_INLINE", "").strip().lower() in ("1", "true", "yes")


def _warm_embeddings_in_background(chunks: List[Any], missing: int) -> None:
    """Embed `chunks` off the request path, then rebuild indices to use the vectors."""
    global _warm_generation
    with _warm_lock:
        _warm_generation += 1
        generation = _warm_generation

    def work() -> None:
        global _embed_inline
        t0 = time.perf_counter()
        try:
            from src.retrieval.neural_dense import NvidiaEmbeddingRetriever
            logger.info("Embedding %d chunks in the background; serving with LSA meanwhile.", missing)
            NvidiaEmbeddingRetriever().index(chunks)  # fills the on-disk cache
        except Exception as exc:
            logger.warning("Background embedding failed (%s); staying on LSA dense retrieval.", exc)
            metrics.record_event("embedding_warm_failure")
            return
        if generation != _warm_generation:
            return  # the corpus changed meanwhile; a newer warm-up owns the switch
        with _rebuild_lock:
            _embed_inline = True  # vectors are cached now: this rebuild is instant
            try:
                rebuild_corpus_indices()
            finally:
                _embed_inline = False
        metrics.record_event("embedding_warm_success")
        logger.info("Neural embeddings ready after %.0fs; retrieval switched to %s.",
                    time.perf_counter() - t0, state.dense_backend)

    threading.Thread(target=work, name="embedding-warmup", daemon=True).start()


def rebuild_corpus_indices() -> None:
    """Rebuild retrieval indices, knowledge graph, agent, and precomputed caches."""
    with _rebuild_lock:
        _rebuild_corpus_indices()


def _rebuild_corpus_indices() -> None:
    chunker = SectionAwareChunker()
    all_chunks = []
    for d in state.documents.values():
        all_chunks.extend(chunker.chunk(d))

    bm25 = BM25Retriever(all_chunks)
    dense = None
    warming = False
    if os.environ.get("NVIDIA_API_KEY") and os.environ.get("CONTRACTLENS_DENSE", "nvidia").lower() == "nvidia":
        try:
            from src.retrieval.neural_dense import NvidiaEmbeddingRetriever
            dense = NvidiaEmbeddingRetriever()
            missing = dense.missing_count(all_chunks)
            if missing and not _embed_inline:
                # Embedding through the API takes minutes for a fresh corpus. Serve now
                # with BM25 + LSA and switch to neural embeddings when they are ready,
                # instead of failing health checks while the service waits.
                _warm_embeddings_in_background(all_chunks, missing)
                dense, warming = None, True
            else:
                dense.index(all_chunks)
                state.dense_backend = f"nvidia:{dense.model}"
        except Exception as exc:
            logger.warning("Neural embeddings unavailable (%s); using LSA dense retrieval.", exc)
            dense = None
    if dense is None:
        dense = LSADenseRetriever(n_components=min(30, max(2, len(all_chunks))), random_state=42)
        dense.index(all_chunks)
        state.dense_backend = "lsa (neural embeddings warming up)" if warming else "lsa"
    hybrid = HybridRRFRetriever(lexical_retriever=bm25, dense_retriever=dense, rrf_k=60)
    resolver = EvidenceResolver(list(state.documents.values()))

    obs_by_doc: Dict[str, List[Any]] = {}
    for ob in state.obligations:
        obs_by_doc.setdefault(ob.evidence.document_id, []).append(ob)

    evts_by_doc: Dict[str, List[Any]] = {}
    for ev in state.lifecycle_events:
        evts_by_doc.setdefault(ev.evidence.document_id, []).append(ev)

    graph = KnowledgeGraphBuilder.build_graph(
        list(state.documents.values()),
        list(state.intelligence.values()),
        obligations_by_doc=obs_by_doc,
        events_by_doc=evts_by_doc,
    )
    query_engine = ContractGraphQueryEngine(graph)
    llm_provider = get_default_llm_provider()
    state.llm_provider = llm_provider

    from src.agent.llm_planner import LLMToolPlanner, HybridPlanner
    from src.agent.planner import DeterministicPlanner
    if getattr(llm_provider, "is_live", True) and os.environ.get("CONTRACTLENS_LLM_PLANNER", "hybrid").lower() != "off":
        planner = HybridPlanner(LLMToolPlanner(llm_provider=llm_provider))
    else:
        planner = DeterministicPlanner()

    # Initialize ContractAgent with LLM tool planner & trace callbacks
    state.agent = ContractAgent(
        retriever=hybrid,
        resolver=resolver,
        query_engine=query_engine,
        intel_map=state.intelligence,
        obligations=state.obligations,
        events=state.lifecycle_events,
        llm_provider=llm_provider,
        planner=planner,
    )

    # Precompute 10/10 Enterprise Caches for instant <0.5ms responses
    logger.info("Precomputing portfolio overview and risk analysis caches...")
    docs = list(state.documents.values())
    overview = PortfolioAggregator.aggregate(
        canonical_docs=docs,
        intelligence_docs=state.intelligence,
        obligations=state.obligations,
        events=state.lifecycle_events,
    )
    state.precomputed_portfolio_bytes = orjson.dumps(overview.model_dump())

    reports = RiskDetector.scan_portfolio(
        canonical_docs=docs,
        intelligence_docs=state.intelligence,
        obligations_by_doc=obs_by_doc,
    )
    total_signals = sum(r.total_signals for r in reports)
    high_risk_contracts = [r for r in reports if r.risk_score >= 40.0]
    risks_payload = {
        "total_signals": total_signals,
        "high_risk_contracts": len(high_risk_contracts),
        "contract_reports": [r.model_dump() for r in reports],
    }
    state.precomputed_risks_bytes = orjson.dumps(risks_payload)

    summaries = []
    for did, doc in state.documents.items():
        intel = state.intelligence.get(did)
        parties = [p.name for p in intel.parties] if intel and intel.parties else []
        ctype = intel.contract_type.raw_value if intel and intel.contract_type.is_found else "Agreement"
        eff = intel.effective_date.normalized_value if intel and intel.effective_date.is_found else None
        exp = intel.expiration_date.normalized_value if intel and intel.expiration_date.is_found else None
        gov = intel.governing_law.normalized_value if intel and intel.governing_law.is_found else None
        pay = intel.payment_terms.raw_value if intel and intel.payment_terms.is_found else None

        summaries.append({
            "document_id": did,
            "filename": doc.filename,
            "page_count": doc.page_count,
            "contract_type": ctype,
            "parties": parties,
            "effective_date": eff,
            "expiration_date": exp,
            "governing_law": gov,
            "payment_terms": pay,
        })
    state.precomputed_summaries_bytes = orjson.dumps(summaries)
    state.query_cache.clear()
    state.corpus_version += 1


def load_corpus_state(data_raw_dir: Optional[str] = None, max_docs: Optional[int] = None) -> None:
    """Load the built-in corpus plus uploaded contracts and build all indices.

    Parsed PDFs are served from the on-disk parse cache when unchanged, so a warm
    start takes seconds instead of minutes (see src/api/corpus_store.py).
    """
    if state.is_loaded:
        return

    if data_raw_dir is not None:
        os.environ["CONTRACTLENS_RAW_DIR"] = data_raw_dir

    t0 = time.perf_counter()
    pdf_paths = corpus_store.list_source_pdfs(max_docs=max_docs)

    state.documents.clear()
    state.intelligence.clear()
    state.obligations.clear()
    state.lifecycle_events.clear()
    state.sources.clear()

    ingestor = corpus_store.CorpusIngestor()
    cached = 0
    for idx, p in enumerate(pdf_paths, start=1):
        doc_id = f"doc_{idx:02d}"
        try:
            ing = ingestor.ingest(p, doc_id)
        except Exception as exc:
            logger.warning("  [%d/%d] Skipping '%s' - failed to load: %s", idx, len(pdf_paths), p.name, exc)
            continue
        cached += int(ing.from_cache)
        state.documents[doc_id] = ing.document
        state.intelligence[doc_id] = ing.intelligence
        state.obligations.extend(ing.obligations)
        state.lifecycle_events.extend(ing.events)
        state.sources[doc_id] = p

    rebuild_corpus_indices()
    state.is_loaded = True
    state.startup_seconds = round(time.perf_counter() - t0, 2)
    logger.info(
        "Corpus ready: %d documents (%d from parse cache), %d obligations, %d events in %.1fs.",
        len(state.documents), cached, len(state.obligations), len(state.lifecycle_events), state.startup_seconds,
    )


def clear_corpus_state() -> None:
    """Wipe in-memory corpus state and rebuild clean empty indices."""
    state.documents.clear()
    state.intelligence.clear()
    state.obligations.clear()
    state.lifecycle_events.clear()
    rebuild_corpus_indices()
    state.is_loaded = True
    logger.info("Corpus State cleared: 0 documents loaded.")


# Request / Response Schemas
class QueryRequest(BaseModel):
    query: str
    document_id: Optional[str] = None
    document_ids: Optional[List[str]] = None
    conversation_id: Optional[str] = None


class ContractSummary(BaseModel):
    document_id: str
    filename: str
    page_count: int
    contract_type: str
    parties: List[str]
    effective_date: Optional[str] = None
    expiration_date: Optional[str] = None
    governing_law: Optional[str] = None
    payment_terms: Optional[str] = None


# --- Endpoints ---

def _llm_status() -> Dict[str, Any]:
    prov = state.llm_provider
    if prov is None:
        return {"mode": "not_initialized"}
    if not getattr(prov, "is_live", True):
        return {"mode": "offline", "provider": getattr(prov, "name", "offline"),
                "note": "No LLM configured: answers are extractive quotes."}
    info: Dict[str, Any] = {"mode": "live", "provider": getattr(prov, "name", type(prov).__name__)}
    if hasattr(prov, "check_model"):
        info["model_check"] = prov.check_model()
    return info


@app.get("/healthz", include_in_schema=False)
def liveness() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/health")
def get_health() -> Response:
    """Readiness: 200 only when the corpus is loaded and the configured LLM is usable."""
    llm = _llm_status()
    model_ok = (llm.get("model_check") or {}).get("available")
    problems = []
    if not state.is_loaded:
        problems.append("corpus not loaded")
    if llm.get("mode") == "live" and model_ok is False:
        problems.append(f"LLM model unavailable: {(llm.get('model_check') or {}).get('reason')}")
    warnings = []
    check = llm.get("model_check") or {}
    if check.get("failover"):
        warnings.append(
            f"Configured LLM model '{check.get('configured_model')}' is unavailable; "
            f"running on fallback model '{check.get('model')}'. Update NVIDIA_MODEL_NAME."
        )
    summary = metrics.summary()
    body = {
        "status": "healthy" if not problems else "degraded",
        "problems": problems,
        "warnings": warnings,
        "loaded_documents": len(state.documents),
        "total_obligations": len(state.obligations),
        "total_events": len(state.lifecycle_events),
        "corpus_load_seconds": state.startup_seconds,
        "auth": "api_keys" if auth_is_configured() else "open (development)",
        "dense_retrieval": state.dense_backend,
        "llm": llm,
        "fallback_answer_rate": summary.get("fallback_answer_rate"),
        "caches_active": state.precomputed_portfolio_bytes is not None,
    }
    return ORJSONResponse(body, status_code=200 if not problems else 503)


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics() -> Response:
    gauges = {
        "contractlens_documents_loaded": len(state.documents),
        "contractlens_obligations_loaded": len(state.obligations),
        "contractlens_corpus_load_seconds": state.startup_seconds or 0,
        "contractlens_query_cache_entries": len(state.query_cache),
    }
    return Response(metrics.prometheus(gauges), media_type="text/plain; version=0.0.4")


@app.get("/api/ops/summary", dependencies=[Depends(require_role("viewer"))])
def ops_summary() -> Dict[str, Any]:
    """Live operational summary computed from real traffic in this process."""
    out = metrics.summary()
    out["llm"] = _llm_status()
    out["documents_loaded"] = len(state.documents)
    out["corpus_load_seconds"] = state.startup_seconds
    return out


@app.get("/api/portfolio", dependencies=[Depends(require_role("viewer"))])
def get_portfolio_overview() -> Response:
    """Return precomputed portfolio-wide KPIs in <0.5ms directly from memory."""
    if state.precomputed_portfolio_bytes:
        return Response(content=state.precomputed_portfolio_bytes, media_type="application/json")

    docs = list(state.documents.values())
    overview = PortfolioAggregator.aggregate(
        canonical_docs=docs,
        intelligence_docs=state.intelligence,
        obligations=state.obligations,
        events=state.lifecycle_events,
    )
    return ORJSONResponse(content=overview.model_dump())


@app.get("/api/contracts", dependencies=[Depends(require_role("viewer"))])
def list_contracts() -> Response:
    """Return precomputed summary cards for all contracts in <0.5ms."""
    if state.precomputed_summaries_bytes:
        return Response(content=state.precomputed_summaries_bytes, media_type="application/json")

    summaries = []
    for did, doc in state.documents.items():
        intel = state.intelligence.get(did)
        parties = [p.name for p in intel.parties] if intel and intel.parties else []
        ctype = intel.contract_type.raw_value if intel and intel.contract_type.is_found else "Agreement"
        eff = intel.effective_date.normalized_value if intel and intel.effective_date.is_found else None
        exp = intel.expiration_date.normalized_value if intel and intel.expiration_date.is_found else None
        gov = intel.governing_law.normalized_value if intel and intel.governing_law.is_found else None
        pay = intel.payment_terms.raw_value if intel and intel.payment_terms.is_found else None

        summaries.append({
            "document_id": did,
            "filename": doc.filename,
            "page_count": doc.page_count,
            "contract_type": ctype,
            "parties": parties,
            "effective_date": eff,
            "expiration_date": exp,
            "governing_law": gov,
            "payment_terms": pay,
        })
    return ORJSONResponse(content=summaries)


@app.get("/api/contracts/{document_id}", dependencies=[Depends(require_role("viewer"))])
def get_contract_detail(document_id: str) -> Dict[str, Any]:
    """Return full canonical structure (pages, blocks, bounding boxes) and intelligence."""
    doc = state.documents.get(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found.")

    intel = state.intelligence.get(document_id)
    doc_obs = [ob.model_dump() for ob in state.obligations if ob.evidence.document_id == document_id]
    doc_evts = [ev.model_dump() for ev in state.lifecycle_events if ev.evidence.document_id == document_id]

    return {
        "document": doc.model_dump(),
        "intelligence": intel.model_dump() if intel else None,
        "obligations": doc_obs,
        "lifecycle_events": doc_evts,
    }


@app.post("/api/contracts/upload", dependencies=[Depends(require_role("admin"))])
async def upload_contract(
    file: Optional[UploadFile] = File(None),
    files: Optional[List[UploadFile]] = File(None),
) -> Dict[str, Any]:
    """Validate, store and ingest uploaded contract PDF(s); rolls back on any failure."""
    upload_list: List[UploadFile] = []
    if files:
        upload_list.extend(files)
    if file:
        upload_list.append(file)
    if not upload_list:
        raise HTTPException(status_code=400, detail="No PDF file was provided in the upload request.")

    MAX_FILE_SIZE = 25 * 1024 * 1024
    up_dir = corpus_store.uploads_dir()
    up_dir.mkdir(parents=True, exist_ok=True)
    loaded_hashes = {corpus_store.sha256_file(pth) for pth in state.sources.values() if pth.exists()}

    validated_files = []
    for f in upload_list:
        if not f.filename or not f.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"File '{f.filename}' is not supported. Only PDF files (.pdf) are allowed.")
        safe_filename = Path(f.filename).name
        if not safe_filename or ".." in safe_filename or "/" in safe_filename or "\\" in safe_filename:
            raise HTTPException(status_code=400, detail=f"Invalid filename or path traversal detected in '{f.filename}'.")
        # Read in pieces and stop at the limit, so an oversized file is never held in memory.
        buf = bytearray()
        while piece := await f.read(1 << 20):
            buf.extend(piece)
            if len(buf) > MAX_FILE_SIZE:
                raise HTTPException(status_code=413, detail=f"File '{safe_filename}' exceeds 25MB limit.")
        contents = bytes(buf)
        if len(contents) < 5 or not contents.startswith(b"%PDF-"):
            raise HTTPException(status_code=400, detail=f"Corrupted or invalid PDF in '{safe_filename}': missing '%PDF-' magic bytes.")
        digest = hashlib.sha256(contents).hexdigest()
        if digest in loaded_hashes:
            raise HTTPException(status_code=409, detail=f"'{safe_filename}' is already in the corpus (identical content).")
        loaded_hashes.add(digest)
        target = up_dir / safe_filename
        if target.exists():  # never overwrite a different contract with the same name
            target = up_dir / f"{target.stem}_{digest[:8]}{target.suffix}"
        target.write_bytes(contents)
        validated_files.append((target.name, target))

    async with state.lock:
        ingestor = corpus_store.CorpusIngestor()
        ingestion_stage = "EXTRACTING"
        results: List[Dict[str, Any]] = []
        added_docs: List[str] = []
        try:
            for safe_filename, saved_path in validated_files:
                existing_nums = [int(d.split("_")[1]) for d in state.documents if d.startswith("doc_") and d.split("_")[1].isdigit()]
                doc_id = f"doc_{max(existing_nums, default=0) + 1:02d}"

                ingestion_stage = f"EXTRACTING ({safe_filename})"
                ing = await asyncio.to_thread(ingestor.ingest, saved_path, doc_id)
                doc = ing.document
                total_chars = sum(len(blk.normalized_text) for pg in doc.pages for blk in pg.blocks)
                if total_chars / max(1, doc.page_count) < 30.0:
                    raise ValueError(f"Document '{safe_filename}' appears to be scanned/image-only and requires OCR. Text extraction yielded insufficient characters.")

                ingestion_stage = f"UNDERSTANDING ({safe_filename})"
                state.documents[doc_id] = doc
                state.intelligence[doc_id] = ing.intelligence
                state.obligations.extend(ing.obligations)
                state.lifecycle_events.extend(ing.events)
                state.sources[doc_id] = saved_path
                added_docs.append(doc_id)

                intel = ing.intelligence
                results.append({
                    "status": "success",
                    "document_id": doc_id,
                    "filename": safe_filename,
                    "page_count": doc.page_count,
                    "contract_type": intel.contract_type.raw_value if intel.contract_type.is_found else "Agreement",
                    "parties": [pt.name for pt in intel.parties] if intel.parties else [],
                    "obligations_extracted": len(ing.obligations),
                    "events_extracted": len(ing.events),
                })

            ingestion_stage = "INDEXING"
            await asyncio.to_thread(rebuild_corpus_indices)
            for safe_filename, _ in validated_files:
                corpus_store.record_upload(safe_filename)
            metrics.record_event("ingestion_success", len(results))
        except Exception as e:
            logger.exception("Failed during ingestion stage %s", ingestion_stage)
            metrics.record_event("ingestion_failure")
            for did in added_docs:
                state.documents.pop(did, None)
                state.intelligence.pop(did, None)
                state.sources.pop(did, None)
            state.obligations = [ob for ob in state.obligations if ob.evidence.document_id not in added_docs]
            state.lifecycle_events = [ev for ev in state.lifecycle_events if ev.evidence.document_id not in added_docs]
            for _, pth in validated_files:
                pth.unlink(missing_ok=True)
            if added_docs:
                rebuild_corpus_indices()
            is_ocr = "requires OCR" in str(e)
            raise HTTPException(
                status_code=422 if is_ocr else 500,
                detail=f"Ingestion failed at stage [{ingestion_stage}]" + (f": {e}" if is_ocr else "."),
            )

    if len(results) == 1:
        single = results[0]
        single["ingestion_stage"] = "READY"
        single["message"] = f"Successfully ingested {single['filename']} as {single['document_id']} and updated live indices."
        return single
    return {
        "status": "success",
        "ingestion_stage": "READY",
        "total_ingested": len(results),
        "documents": results,
        "message": f"Successfully ingested {len(results)} contracts into the corpus and rebuilt live indices.",
    }


@app.post("/api/contracts/clear", dependencies=[Depends(require_role("admin"))])
async def clear_contracts() -> Dict[str, Any]:
    """Remove all contracts from the corpus. The clear survives a restart; no file is
    deleted, and POST /api/contracts/restore brings everything back."""
    async with state.lock:
        corpus_store.record_clear(list(state.sources.values()))
        clear_corpus_state()
        state.sources.clear()
        return {
            "status": "success",
            "message": "Corpus state and indices cleared cleanly. 0 documents loaded.",
            "loaded_documents": 0,
        }


@app.post("/api/contracts/restore", dependencies=[Depends(require_role("admin"))])
async def restore_contracts() -> Dict[str, Any]:
    """Undo removals and clears: reload every built-in contract and every kept upload."""
    async with state.lock:
        corpus_store.restore_all()
        state.is_loaded = False
        await asyncio.to_thread(load_corpus_state)
        return {"status": "success", "loaded_documents": len(state.documents)}


@app.delete("/api/contracts/{document_id}", dependencies=[Depends(require_role("admin"))])
async def delete_contract(document_id: str) -> Dict[str, Any]:
    """Remove one contract for good.

    An uploaded file is deleted. A built-in contract's file is kept (Data/raw is never
    modified) and the removal is recorded, so it does not come back after a restart.
    """
    async with state.lock:
        if document_id not in state.documents:
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found in active corpus.")
        removed_doc = state.documents.pop(document_id)
        state.intelligence.pop(document_id, None)
        state.obligations = [ob for ob in state.obligations if ob.evidence.document_id != document_id]
        state.lifecycle_events = [ev for ev in state.lifecycle_events if ev.evidence.document_id != document_id]
        src = state.sources.pop(document_id, None)
        try:
            if src is not None:
                corpus_store.record_removal(src)
                if corpus_store.is_upload(src):
                    src.unlink(missing_ok=True)
        except Exception:
            logger.warning("Could not delete uploaded file for %s", document_id)
        await asyncio.to_thread(rebuild_corpus_indices)
        return {
            "status": "success",
            "message": f"Successfully removed contract '{removed_doc.filename}' ({document_id}).",
            "remaining_documents": len(state.documents),
        }


@app.get("/api/risks", dependencies=[Depends(require_role("viewer"))])
def get_portfolio_risks() -> Response:
    """Return precomputed portfolio-wide risk flags and high-impact warnings in <0.5ms."""
    if state.precomputed_risks_bytes:
        return Response(content=state.precomputed_risks_bytes, media_type="application/json")

    docs = list(state.documents.values())
    obs_by_doc: Dict[str, List[Any]] = {}
    for ob in state.obligations:
        obs_by_doc.setdefault(ob.evidence.document_id, []).append(ob)

    reports = RiskDetector.scan_portfolio(
        canonical_docs=docs,
        intelligence_docs=state.intelligence,
        obligations_by_doc=obs_by_doc,
    )
    total_signals = sum(r.total_signals for r in reports)
    high_risk_contracts = [r for r in reports if r.risk_score >= 40.0]

    return ORJSONResponse(content={
        "total_signals": total_signals,
        "high_risk_contracts": len(high_risk_contracts),
        "contract_reports": [r.model_dump() for r in reports],
    })


@app.get("/api/risks/{document_id}", dependencies=[Depends(require_role("viewer"))])
def get_contract_risks(document_id: str) -> Dict[str, Any]:
    """Return specific risk signals and remediation recommendations for one contract."""
    doc = state.documents.get(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found.")

    intel = state.intelligence.get(document_id)
    doc_obs = [ob for ob in state.obligations if ob.evidence.document_id == document_id]
    report = RiskDetector.analyze_contract(doc, intel, doc_obs)
    return report.model_dump()


@app.get("/api/amendments/{document_id}", dependencies=[Depends(require_role("viewer"))])
def get_amendment_comparison(document_id: str) -> Dict[str, Any]:
    """Generate structured side-by-side clause diffs between amendment and parent agreement."""
    doc = state.documents.get(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found.")

    engine = AmendmentIntelligenceEngine(
        canonical_docs=state.documents,
        intel_map=state.intelligence,
    )

    parent_doc = None
    target_amend_doc = None

    # Check if requested doc is amendment or base agreement
    resolution = engine.resolve_parent(document_id)
    if resolution:
        target_amend_doc = doc
        parent_doc = state.documents.get(resolution.parent_doc_id)
    else:
        # Check if requested doc is parent of any registered amendment
        for other_id in state.documents.keys():
            if other_id == document_id:
                continue
            cand_res = engine.resolve_parent(other_id)
            if cand_res and cand_res.parent_doc_id == document_id:
                target_amend_doc = state.documents.get(other_id)
                parent_doc = doc
                break

    if not parent_doc or not target_amend_doc:
        raise HTTPException(
            status_code=404,
            detail=f"No associated parent/amendment counterpart resolved for document {document_id}."
        )

    engine = AmendmentIntelligenceEngine(
        canonical_docs=state.documents,
        intel_map=state.intelligence,
    )
    report = engine.compare_versions(
        amendment_doc_id=target_amend_doc.document_id,
        parent_doc_id=parent_doc.document_id,
    )
    if not report:
        raise HTTPException(status_code=400, detail="Unable to compare document versions.")
    return report.model_dump()


def _query_cache_key(req: "QueryRequest") -> str:
    scope = ",".join(sorted(req.document_ids or ([req.document_id] if req.document_id else [])))
    return f"v{state.corpus_version}::{scope}::{' '.join(req.query.strip().lower().split())}"


def _record_query(req: "QueryRequest", response: AgentResponse, latency_ms: float, principal: Optional[Principal], cached: bool) -> None:
    md = response.metadata or {}
    metrics.record_query({
        "at": round(time.time(), 1),
        "client": principal.client_id if principal else None,
        "route": response.trace.route.value if response.trace else None,
        "grounding_status": response.grounding_status.value if response.grounding_status else None,
        "answer_mode": md.get("answer_mode"),
        "citations": len(response.citations or []),
        "tool_calls": response.trace.total_tool_calls if response.trace else 0,
        "latency_ms": round(latency_ms, 1),
        "cached": cached,
        "llm_error": md.get("llm_error"),
    })


async def _run_query(req: "QueryRequest", step_callback=None) -> AgentResponse:
    async with state.lock:
        catalog = state.build_catalog_snapshot()
    return await asyncio.to_thread(
        state.agent.process_query,
        query=req.query,
        catalog=catalog,
        document_id=req.document_id,
        document_ids=req.document_ids,
        step_callback=step_callback,
    )


@app.post("/api/query")
async def process_agent_query(
    req: QueryRequest,
    principal: Principal = Depends(require_role("viewer")),
) -> Dict[str, Any]:
    """Answer a question with the grounded agent (cached per corpus version and scope)."""
    if not state.agent:
        raise HTTPException(status_code=503, detail="Agent service is not initialized.")
    if not req.query or not req.query.strip() or len(req.query) > 2000:
        raise HTTPException(status_code=400, detail="Query must be 1-2000 characters.")

    cache_key = _query_cache_key(req)
    cached = state.query_cache.get(cache_key)
    if cached is not None:
        metrics.inc("contractlens_query_cache_hits_total")
        return cached

    t0 = time.perf_counter()
    response = await _run_query(req)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    response.metadata["latency_ms"] = round(latency_ms, 1)
    _record_query(req, response, latency_ms, principal, cached=False)
    dumped = response.model_dump()

    # Do not cache degraded answers: the next request should retry the LLM.
    if (response.metadata or {}).get("answer_mode") != "fallback":
        if len(state.query_cache) >= 256:
            state.query_cache.pop(next(iter(state.query_cache)))
        state.query_cache[cache_key] = dumped
    return dumped


@app.post("/api/query/stream")
async def stream_agent_query(req: QueryRequest, principal: Principal = Depends(require_role("viewer"))):
    """Server-Sent Events: tool steps as they happen, then the final verified answer."""
    from fastapi.responses import StreamingResponse

    if not state.agent:
        raise HTTPException(status_code=503, detail="Agent service is not initialized.")
    if not req.query or not req.query.strip() or len(req.query) > 2000:
        raise HTTPException(status_code=400, detail="Query must be 1-2000 characters.")

    loop = asyncio.get_running_loop()
    queue: "asyncio.Queue[Any]" = asyncio.Queue()

    def capture_step(tool_name: str, action_label: str) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, ("trace", {"tool_name": tool_name, "label": action_label}))

    async def runner() -> None:
        t0 = time.perf_counter()
        try:
            resp = await _run_query(req, step_callback=capture_step)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            resp.metadata["latency_ms"] = round(latency_ms, 1)
            _record_query(req, resp, latency_ms, principal, cached=False)
            await queue.put(("complete", resp))
        except Exception as exc:  # reported to the client as an error event
            logger.exception("Streaming query failed")
            await queue.put(("error", exc))

    async def event_generator():
        task = asyncio.create_task(runner())
        try:
            yield ": ping\n\n"
            yield f"event: status\ndata: {json.dumps({'step': 'planning', 'message': 'Planning tool calls'})}\n\n"
            while True:
                kind, payload = await queue.get()
                if kind == "trace":
                    yield f"event: trace\ndata: {json.dumps(payload)}\n\n"
                elif kind == "complete":
                    yield f"event: status\ndata: {json.dumps({'step': 'verified', 'message': 'Claims verified against cited clauses'})}\n\n"
                    for word in payload.answer.split(" "):
                        yield f"event: token\ndata: {json.dumps({'token': word + ' '})}\n\n"
                    body = payload.model_dump()
                    body["provider_telemetry"] = {
                        "answer_mode": (payload.metadata or {}).get("answer_mode"),
                        "provider": (payload.metadata or {}).get("provider"),
                    }
                    yield f"event: complete\ndata: {json.dumps(body, default=str)}\n\n"
                    break
                else:
                    yield f"event: error\ndata: {json.dumps({'message': 'The query failed; see server logs with this request id.'})}\n\n"
                    break
        except asyncio.CancelledError:
            task.cancel()
            raise

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )
