# ContractLens

Ask questions about your business contracts and get answers that cite the exact clause and page. ContractLens also extracts obligations and deadlines, compares amendments with the agreements they change, and flags risky terms.

## What it does

| Capability | How |
|---|---|
| Grounded Q&A | Hybrid retrieval (BM25 + neural embeddings) → LLM answer with `[E#]` evidence ids → independent claim verification → citations with page and bounding box |
| Obligations & deadlines | Rule-based extraction of 3,000+ obligations and lifecycle events from the 18-contract sample corpus |
| Amendments | Links an amendment to its parent agreement and produces a section-by-section before/after diff |
| Risk signals | Auto-renewal traps, uncapped liability, short cure periods, asymmetric termination, payment penalties |
| Portfolio | Cross-contract knowledge graph: parties, governing law, payment terms |

Every answer carries a label:

| Label | Meaning |
|---|---|
| `supported` | Every factual claim was checked against a cited clause |
| `partially_supported` | Some claims verified, some not |
| `insufficient_evidence` | The contracts do not contain the answer (the system refuses rather than guesses) |
| `general_knowledge` | A definition of a term, not a claim about a contract |
| `unsupported` / `contradicted` | Claims could not be verified, or the clause says otherwise |

and an `answer_mode`: `llm`, `offline` (no LLM configured), `fallback` (LLM failed; answer quotes the contract) or `structured`.

In `offline` and `fallback` mode the answer is a set of verbatim quotes. `supported` then means only that the quotes are accurate; nothing has checked that they answer the question. The API reports this as `metadata.answers_question_checked: false` and the UI shows "Quoted from contract · relevance not checked" instead of "Verified".

## Architecture

```
PDF ─► StructuralReconstructor (PyMuPDF, blocks + bboxes) ─► parse cache (Data/cache)
     ─► Intelligence / Obligation / Lifecycle extractors
     ─► Chunker ─► BM25 + NVIDIA embeddings (cached) ─► Hybrid RRF retriever
     ─► Knowledge graph, risk detector, amendment engine

Question ─► Query understanding ─► document resolver (which contract?) ─► router
         ─► planner (rules; LLM only for open questions) ─► tools
         ─► evidence bundle ─► LLM answer ─► claim verifier ─► labelled answer + citations
```

- Backend: FastAPI (`src/api/server.py`), Python 3.11+.
- Frontend: React + Vite (`frontend/`).
- LLM and embeddings: NVIDIA NIM (`src/rag/nvidia_provider.py`, `src/retrieval/neural_dense.py`). Without a key the system runs fully offline with extractive answers.

## Run locally

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
cp .env.example .env            # add NVIDIA_API_KEY for LLM answers (optional)
python scripts/build_parse_cache.py   # one-time: parse the sample contracts
uvicorn src.api.server:app --port 8000
cd frontend && npm ci && npm run dev  # http://localhost:5173
```

## Deploy

```bash
docker compose up --build   # parse cache is baked into the image; starts in seconds
```

Production requires `CONTRACTLENS_API_KEYS` (`key:role` pairs; roles `viewer`, `admin`) and `CONTRACTLENS_CORS_ORIGINS`. See `.env.example`.

## Operate

- `GET /api/health` – readiness (503 if the corpus is not loaded or the LLM model is unavailable)
- `GET /metrics` – Prometheus metrics (latency, LLM calls/tokens/failures, fallback answers, ingestion)
- `GET /api/ops/summary` – live operational summary
- Runbooks and alert thresholds: [`docs/OPERATIONS.md`](docs/OPERATIONS.md)

## Quality

`scripts/evaluate.py` sends the 40-question gold set (`experiments/evaluation/benchmark_dataset.py`) and the 60-question adversarial set through the real API and checks answers against the expected answers. CI runs it as a release gate (`.github/workflows/ci.yml`): ≥85 % correct, 100 % refusals on unanswerable questions, no wrong answer labelled `supported`.

Older numbers in `experiments/*/README.md` were produced with an offline mock LLM and a scorer that did not check correctness; use `scripts/evaluate.py` results instead.

## Tests

```bash
pytest -q
```

## Repository layout

```
src/api         FastAPI app, auth, corpus store, observability
src/agent       understanding, router, planners, tools, executor
src/rag         prompts, LLM providers, answer generator, claim verifier
src/retrieval   chunking, BM25, embeddings, hybrid fusion, reranker
src/ingestion   PDF reconstruction and extraction
src/graph       contract knowledge graph
src/temporal    obligations timeline, amendment engine
src/risk        risk signals
frontend/       React UI
scripts/        cache build, evaluation gate
experiments/    research benchmarks and datasets
Data/raw        sample contracts (18 PDFs)
```
