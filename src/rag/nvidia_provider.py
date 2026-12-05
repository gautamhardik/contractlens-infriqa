"""NVIDIA NIM LLM provider for ContractLens.

Failures are surfaced, not hidden: `generate` raises LLMUnavailableError and
callers decide how to degrade (the answer generator marks such answers
`answer_mode="fallback"`, and the fallback rate is exported as a metric).
The previous version silently switched to the offline extractive provider on any
error, which hid a retired model (HTTP 410) for weeks.

Environment:
- NVIDIA_API_KEY             required
- NVIDIA_MODEL_NAME          default: nvidia/nemotron-3.5-super-vl-120b-a12b
- NVIDIA_TIMEOUT_SECONDS     default 45
- NVIDIA_MAX_TOKENS          default 1500
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

from src.rag.generator import BaseLLMProvider, LLMUnavailableError

logger = logging.getLogger("contractlens.nvidia")

DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
BASE_URL = "https://integrate.api.nvidia.com/v1"


def _metrics():
    try:
        from src.api.observability import metrics
        return metrics
    except Exception:  # observability is optional for offline tools/tests
        return None


def extract_json_object(text: str, required_key: Optional[str] = None) -> Optional[str]:
    """Return the first balanced JSON object in `text` (optionally containing `required_key`)."""
    cleaned = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    start = cleaned.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(cleaned)):
            c = cleaned[i]
            if esc:
                esc = False
                continue
            if c == "\\":
                esc = True
                continue
            if c == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start:i + 1]
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict) and (required_key is None or required_key in parsed):
                            return candidate
                    except json.JSONDecodeError:
                        pass
                    break
        start = cleaned.find("{", start + 1)
    return None


class NvidiaNIMProvider(BaseLLMProvider):
    """Chat-completions client for NVIDIA NIM with retries and telemetry."""

    DEFAULT_MODEL = DEFAULT_MODEL
    ENDPOINT_URL = f"{BASE_URL}/chat/completions"

    _model_check_lock = threading.Lock()
    _model_check: Dict[str, Any] = {}

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        max_retries: int = 2,
        max_tokens: Optional[int] = None,
        fallback_provider: Optional[BaseLLMProvider] = None,  # accepted for backward compatibility; unused
    ):
        self.api_key = api_key or os.environ.get("NVIDIA_API_KEY", "")
        self.model_name = model_name or os.environ.get("NVIDIA_MODEL_NAME") or DEFAULT_MODEL
        # Providers retire models with little notice. If the configured model is gone,
        # the next listed model takes over; the switch is logged, counted and shown in
        # /api/health, so it is never silent.
        self.configured_model = self.model_name
        listed = os.environ.get("NVIDIA_FALLBACK_MODELS")
        candidates = listed.split(",") if listed is not None else [DEFAULT_MODEL]
        self.fallback_models = [c.strip() for c in candidates if c.strip() and c.strip() != self.model_name]
        # NVIDIA_THINKING=off sends chat_template_kwargs.enable_thinking=false: the model
        # answers without hidden reasoning (several times faster; measure accuracy first).
        self.thinking = os.environ.get("NVIDIA_THINKING", "on").strip().lower() not in ("off", "false", "0", "no")
        self._kwargs_rejected = False
        self.failover_reason: Optional[str] = None
        self._switch_lock = threading.Lock()
        self.timeout_seconds = float(timeout_seconds or os.environ.get("NVIDIA_TIMEOUT_SECONDS", "45"))
        self.max_tokens = int(max_tokens or os.environ.get("NVIDIA_MAX_TOKENS", "1500"))
        self.max_retries = max(1, max_retries)

    @property
    def name(self) -> str:
        return f"nvidia:{self.model_name}"

    def _fail_over(self, failed_model: str, reason: str, offered: Optional[set] = None) -> bool:
        """Switch to the next fallback model. Returns False when none is left."""
        with self._switch_lock:
            if self.model_name != failed_model:
                return True  # another request already switched
            for candidate in self.fallback_models:
                if offered is not None and candidate not in offered:
                    continue
                self.fallback_models = [c for c in self.fallback_models if c != candidate]
                self.model_name = candidate
                self.failover_reason = f"{failed_model}: {reason}"
                logger.error("LLM model '%s' is unavailable (%s); now using fallback model '%s'. "
                             "Update NVIDIA_MODEL_NAME.", failed_model, reason, candidate)
                m = _metrics()
                if m:
                    m.record_event("llm_model_failover")
                return True
            return False

    def _post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(
            self.ENDPOINT_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def generate(self, system_prompt: str, user_prompt: str, purpose: str = "answer") -> str:
        if not self.api_key:
            raise LLMUnavailableError("NVIDIA_API_KEY is not configured.")

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt + "\n\nOutput ONLY one valid JSON object. Your first character must be '{'."},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
        }
        if not self.thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        m = _metrics()
        last_error = "unknown error"
        attempt = 0
        while attempt < self.max_retries:
            attempt += 1
            payload["model"] = self.model_name
            t0 = time.perf_counter()
            try:
                body = self._post(payload)
                elapsed = time.perf_counter() - t0
                usage = body.get("usage") or {}
                msg = ((body.get("choices") or [{}])[0].get("message") or {})
                content = (msg.get("content") or "").strip()
                if m:
                    m.record_llm_call(purpose, self.model_name, "ok" if content else "empty", elapsed,
                                      int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0))
                finish = (body.get("choices") or [{}])[0].get("finish_reason")
                if content and finish == "length" and payload["max_tokens"] < self.max_tokens * 2:
                    # The answer was cut off at the token limit: ask again with more room
                    # once, rather than return half a sentence.
                    payload["max_tokens"] = self.max_tokens * 2
                    attempt -= 1
                    continue
                if content:
                    return content
                # The model used its whole budget on hidden reasoning and wrote no answer.
                # Its reasoning text is not an answer and must never be shown as one.
                # Ask once more with reasoning switched off, which always leaves room
                # for the answer; doubling the budget did not (3000 tokens of reasoning
                # were observed on a 1500-token budget).
                last_error = "model returned reasoning but no answer text"
                if "chat_template_kwargs" not in payload:
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
                    attempt -= 1
                    continue
                break
            except urllib.error.HTTPError as he:
                elapsed = time.perf_counter() - t0
                detail = he.read().decode("utf-8", errors="ignore")[:300]
                last_error = f"HTTP {he.code}: {detail}"
                if m:
                    m.record_llm_call(purpose, self.model_name, f"http_{he.code}", elapsed, error=last_error)
                logger.warning("NVIDIA NIM %s (attempt %d/%d, model %s)", last_error, attempt, self.max_retries, self.model_name)
                if he.code in (404, 410):  # model retired or unknown: try the next one now
                    if self._fail_over(payload["model"], f"HTTP {he.code}"):
                        attempt = 0
                        continue
                    break
                if he.code == 400 and "chat_template_kwargs" in payload and not self._kwargs_rejected:
                    # This model does not accept the reasoning switch: send without it.
                    self._kwargs_rejected = True
                    self.thinking = True
                    payload.pop("chat_template_kwargs")
                    attempt -= 1
                    continue
                if he.code not in (408, 429, 500, 502, 503, 504):
                    break
            except Exception as ex:  # timeouts, connection resets
                elapsed = time.perf_counter() - t0
                last_error = f"{type(ex).__name__}: {ex}"
                if m:
                    m.record_llm_call(purpose, self.model_name, "error", elapsed, error=last_error)
                logger.warning("NVIDIA NIM call failed (attempt %d/%d): %s", attempt, self.max_retries, last_error)
            time.sleep(min(4.0, 1.0 * attempt))
        raise LLMUnavailableError(last_error)

    def check_model(self, ttl_seconds: float = 600.0) -> Dict[str, Any]:
        """Verify the configured model is listed by the endpoint (cached)."""
        now = time.time()
        with self._model_check_lock:
            cached = self._model_check.get(self.model_name)
            if cached and now - cached["checked_at"] < ttl_seconds:
                return cached
        result: Dict[str, Any] = {"model": self.model_name, "checked_at": now}
        if not self.api_key:
            result.update(available=False, reason="NVIDIA_API_KEY not configured")
        else:
            try:
                req = urllib.request.Request(f"{BASE_URL}/models", headers={"Authorization": f"Bearer {self.api_key}"})
                with urllib.request.urlopen(req, timeout=10) as resp:
                    ids = {d.get("id") for d in json.loads(resp.read().decode("utf-8")).get("data", [])}
                if self.model_name not in ids:
                    self._fail_over(self.model_name, "not offered by endpoint", offered=ids)
                    result["model"] = self.model_name
                result.update(available=self.model_name in ids,
                              reason=None if self.model_name in ids else "model not offered by endpoint (retired or misspelled)")
            except Exception as ex:
                result.update(available=None, reason=f"could not check: {type(ex).__name__}")
        result.update(configured_model=self.configured_model,
                      failover=self.model_name != self.configured_model,
                      failover_reason=self.failover_reason)
        with self._model_check_lock:
            self._model_check[result["model"]] = result
        return result
