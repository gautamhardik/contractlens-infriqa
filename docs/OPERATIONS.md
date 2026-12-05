# ContractLens — Operations Runbook

## Endpoints for operators

| Endpoint | Auth | Purpose |
|---|---|---|
| `GET /healthz` | none | Liveness: process is up. Used by the container `HEALTHCHECK`. |
| `GET /api/health` | none | Readiness. **503** when the corpus is not loaded or the configured LLM model is not offered by the endpoint. Reports `llm.mode` (`live` / `offline`), `llm.model_check`, `dense_retrieval` backend, `auth` mode, `corpus_load_seconds`, `fallback_answer_rate`. |
| `GET /metrics` | none (scrape inside the private network) | Prometheus metrics, listed below. |
| `GET /api/ops/summary` | viewer | JSON: p50/p95 latency, supported / insufficient-evidence / fallback rates, LLM success rate, token totals, last LLM error, last 20 queries. |

Every response carries `X-Request-ID`; JSON logs (`CONTRACTLENS_LOG_FORMAT=json`) include the same `request_id`.

## Metrics

| Metric | Type | Labels |
|---|---|---|
| `contractlens_http_requests_total` | counter | method, path, status |
| `contractlens_http_latency_seconds` | histogram | path |
| `contractlens_queries_total` | counter | route, grounding, mode |
| `contractlens_query_latency_seconds` | histogram | – |
| `contractlens_query_cache_hits_total` | counter | – |
| `contractlens_llm_calls_total` | counter | purpose (plan/answer), model, outcome (`ok`, `http_410`, `error`, …) |
| `contractlens_llm_latency_seconds` | histogram | purpose |
| `contractlens_llm_tokens_total` | counter | kind (prompt/completion), model |
| `contractlens_embedding_calls_total` | counter | model, outcome |
| `contractlens_events_total` | counter | event (`ingestion_success`, `ingestion_failure`) |
| `contractlens_documents_loaded`, `contractlens_corpus_load_seconds`, `contractlens_query_cache_entries` | gauge | – |

## Alerts (suggested thresholds)

| Alert | Condition | Why |
|---|---|---|
| LLM down | `/api/health` 503 with "LLM model unavailable", or `rate(contractlens_llm_calls_total{outcome!="ok"}[10m]) / rate(contractlens_llm_calls_total[10m]) > 0.2` | Answers degrade to extractive quotes (`answer_mode=fallback`). |
| Fallback answers | `fallback_answer_rate > 0.05` in `/api/ops/summary` | Users are getting non-LLM answers. |
| Slow answers | p95 `contractlens_query_latency_seconds` > 15 s for 10 min | Model or network slowdown. |
| Ingestion failures | `increase(contractlens_events_total{event="ingestion_failure"}[1h]) > 0` | Uploads rejected (often scanned PDFs needing OCR). |
| Auth abuse | spike in `contractlens_http_requests_total{status="401"}` or `{status="429"}` | Key guessing or a misbehaving client. |

## Runbooks

### LLM model retired / unavailable (`HTTP 410`, health 503)
1. `GET /api/health` → read `llm.model_check.reason`.
2. List models: `curl -H "Authorization: Bearer $NVIDIA_API_KEY" https://integrate.api.nvidia.com/v1/models`.
3. Set `NVIDIA_MODEL_NAME` to an offered chat model and restart.
4. Run the quality gate before announcing the fix: `python scripts/evaluate.py llm out.json --gate`.

### Slow first start
Startup is dominated by PDF parsing. The Docker image pre-parses the built-in corpus (`scripts/build_parse_cache.py`), so a container loads 18 contracts in seconds. Uploaded contracts are parsed once; their parse cache, their embedding vectors and the corpus manifest are kept in `Data/uploads/.state`, next to the uploaded PDFs. Mount persistent storage at `/app/Data/uploads` (the image declares it as a volume) and uploads, upload order (document ids) and removals survive restarts and redeploys. Without persistent storage only the built-in contracts come back. Removing a built-in contract records the removal in the manifest and leaves the file in `Data/raw`; upload the same PDF again to restore it. `POST /api/contracts/clear` removes every contract from the corpus and the clear survives a restart; no file is deleted. `POST /api/contracts/restore` (admin) undoes all removals and clears and reloads the full corpus. If `corpus_load_seconds` is large, check the cache directory is writable.

### Answers marked "Not found in contracts" for facts that exist
1. Check the question names the contract clearly; the resolver only scopes when one contract clearly wins (`src/catalog/doc_resolver.py`).
2. Inspect `metadata.understanding.target_document_id` and the `trace` in the `/api/query` response.
3. Add the question with its gold answer to `experiments/evaluation/benchmark_dataset.py` and re-run the gate.

### Rotating API keys
Add the new key to `CONTRACTLENS_API_KEYS`, deploy, move clients, then remove the old key. Keys are compared in constant time and never logged (logs show a fingerprint `key_xxxxxxxxxxxx`).

## Release checklist
1. `pytest -q` passes.
2. `python scripts/evaluate.py llm out.json --gate` passes (≥85 % correct on core40, 100 % safe refusals, 0 wrong answers labelled supported, 0 errors).
3. `/api/health` returns 200 on the new deployment; `llm.model_check.available` is `true`.
