"""Operational telemetry for ContractLens: metrics, request ids, structured logs.

All numbers here are measured from real traffic in this process. Nothing is
synthesised: an endpoint with no traffic reports zeros.

Exposed via:
- GET /metrics            Prometheus text format (scrape target)
- GET /api/ops/summary    JSON summary used by the operations dashboard
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import defaultdict, deque
from contextvars import ContextVar
from typing import Any, Deque, Dict, List, Optional, Tuple

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

# Prometheus-style latency buckets (seconds)
_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)


class _Histogram:
    def __init__(self) -> None:
        self.counts = [0] * (len(_BUCKETS) + 1)
        self.total = 0.0
        self.n = 0
        self.recent: Deque[float] = deque(maxlen=1000)

    def observe(self, seconds: float) -> None:
        self.n += 1
        self.total += seconds
        self.recent.append(seconds)
        for i, b in enumerate(_BUCKETS):
            if seconds <= b:
                self.counts[i] += 1
                return
        self.counts[-1] += 1

    def quantile(self, q: float) -> Optional[float]:
        if not self.recent:
            return None
        s = sorted(self.recent)
        return s[min(len(s) - 1, int(q * len(s)))]


class Metrics:
    """Thread-safe in-process metrics registry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.counters: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], float] = defaultdict(float)
        self.histograms: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], _Histogram] = {}
        self.recent_queries: Deque[Dict[str, Any]] = deque(maxlen=200)
        self.last_llm_error: Optional[Dict[str, Any]] = None

    @staticmethod
    def _key(name: str, labels: Optional[Dict[str, str]]) -> Tuple[str, Tuple[Tuple[str, str], ...]]:
        return name, tuple(sorted((labels or {}).items()))

    def inc(self, name: str, value: float = 1.0, **labels: str) -> None:
        with self._lock:
            self.counters[self._key(name, labels)] += value

    def observe(self, name: str, seconds: float, **labels: str) -> None:
        with self._lock:
            k = self._key(name, labels)
            if k not in self.histograms:
                self.histograms[k] = _Histogram()
            self.histograms[k].observe(seconds)

    def record_event(self, event: str, count: int = 1) -> None:
        self.inc("contractlens_events_total", count, event=event)

    # --- LLM ---------------------------------------------------------------
    def record_llm_call(self, purpose: str, model: str, outcome: str, seconds: float,
                        prompt_tokens: int = 0, completion_tokens: int = 0,
                        error: Optional[str] = None) -> None:
        self.inc("contractlens_llm_calls_total", purpose=purpose, model=model, outcome=outcome)
        self.observe("contractlens_llm_latency_seconds", seconds, purpose=purpose)
        if prompt_tokens:
            self.inc("contractlens_llm_tokens_total", prompt_tokens, kind="prompt", model=model)
        if completion_tokens:
            self.inc("contractlens_llm_tokens_total", completion_tokens, kind="completion", model=model)
        if error:
            with self._lock:
                self.last_llm_error = {"at": time.time(), "model": model, "error": error[:300]}

    # --- Queries -----------------------------------------------------------
    def record_query(self, record: Dict[str, Any]) -> None:
        self.inc("contractlens_queries_total", route=str(record.get("route")),
                 grounding=str(record.get("grounding_status")), mode=str(record.get("answer_mode")))
        self.observe("contractlens_query_latency_seconds", record.get("latency_ms", 0) / 1000.0)
        with self._lock:
            self.recent_queries.append(record)

    # --- Export ------------------------------------------------------------
    def prometheus(self, gauges: Optional[Dict[str, float]] = None) -> str:
        lines: List[str] = []
        with self._lock:
            for (name, labels), v in sorted(self.counters.items()):
                lines.append(f"{name}{_fmt(labels)} {v}")
            for (name, labels), h in sorted(self.histograms.items(), key=lambda kv: kv[0]):
                cum = 0
                for i, b in enumerate(_BUCKETS):
                    cum += h.counts[i]
                    lines.append(f"{name}_bucket{_fmt(labels + (('le', str(b)),))} {cum}")
                cum += h.counts[-1]
                lines.append(f"{name}_bucket{_fmt(labels + (('le', '+Inf'),))} {cum}")
                lines.append(f"{name}_sum{_fmt(labels)} {h.total}")
                lines.append(f"{name}_count{_fmt(labels)} {h.n}")
        for name, v in (gauges or {}).items():
            lines.append(f"{name} {v}")
        return "\n".join(lines) + "\n"

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            recent = list(self.recent_queries)
            qh = self.histograms.get(self._key("contractlens_query_latency_seconds", None))
            llm_calls = {k: v for k, v in self.counters.items() if k[0] == "contractlens_llm_calls_total"}
            tokens = {k: v for k, v in self.counters.items() if k[0] == "contractlens_llm_tokens_total"}
            last_err = self.last_llm_error
        n = len(recent)

        def share(pred) -> Optional[float]:
            return round(sum(1 for r in recent if pred(r)) / n, 4) if n else None

        llm_total = sum(llm_calls.values())
        llm_ok = sum(v for k, v in llm_calls.items() if dict(k[1]).get("outcome") == "ok")
        return {
            "uptime_seconds": round(time.time() - self.started_at, 1),
            "queries_observed": n,
            "latency_p50_ms": round(qh.quantile(0.5) * 1000) if qh and qh.recent else None,
            "latency_p95_ms": round(qh.quantile(0.95) * 1000) if qh and qh.recent else None,
            "insufficient_evidence_rate": share(lambda r: r.get("grounding_status") == "insufficient_evidence"),
            "supported_rate": share(lambda r: r.get("grounding_status") == "supported"),
            "fallback_answer_rate": share(lambda r: r.get("answer_mode") == "fallback"),
            "llm_calls": int(llm_total),
            "llm_success_rate": round(llm_ok / llm_total, 4) if llm_total else None,
            "llm_tokens": {f"{dict(k[1]).get('kind')}": int(v) for k, v in tokens.items()},
            "last_llm_error": last_err,
            "recent_queries": recent[-20:],
        }


def _fmt(labels: Tuple[Tuple[str, str], ...]) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{k}="{str(v).replace(chr(34), "")}"' for k, v in labels)
    return "{" + inner + "}"


metrics = Metrics()


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assigns a request id, times every request and records HTTP metrics."""

    async def dispatch(self, request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        token = request_id_var.set(rid)
        t0 = time.perf_counter()
        route = request.scope.get("route")
        try:
            response = await call_next(request)
            status_code = response.status_code
        except Exception:
            status_code = 500
            raise
        finally:
            elapsed = time.perf_counter() - t0
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            metrics.inc("contractlens_http_requests_total", method=request.method, path=path, status=str(status_code))
            metrics.observe("contractlens_http_latency_seconds", elapsed, path=path)
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = rid
        return response


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_var.get(),
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)[-2000:]
        return json.dumps(payload, ensure_ascii=False)


def configure_logging() -> None:
    import os
    level = os.environ.get("CONTRACTLENS_LOG_LEVEL", "INFO").upper()
    root = logging.getLogger()
    if os.environ.get("CONTRACTLENS_LOG_FORMAT", "json").lower() == "json":
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        root.handlers = [handler]
    root.setLevel(level)
