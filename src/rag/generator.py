"""LLM Provider Abstraction and Generators for ContractLens (Phase 16).

Provides:
- BaseLLMProvider: Injectable interface for text/structured generation.
- FakeLLMProvider: Deterministic test provider returning programmed or grounded responses.
- GeminiLLMProvider: Optional live provider using Google GenAI SDK if credentials are present.
- GroundedAnswerGenerator: Formats EvidenceBundle, calls provider, and extracts structured claims.
"""

import os
import re
import json
import time
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Tuple

from src.evidence.models import EvidenceBundle, EvidenceSpan
from src.rag.models import GroundedClaim, GroundedAnswer, ClaimVerificationStatus
from src.rag.prompts import SYSTEM_GROUNDING_PROMPT, format_evidence_for_prompt, build_rag_user_prompt


class LLMUnavailableError(RuntimeError):
    """Raised by a live provider when no answer could be obtained (network, quota, retired model)."""


class BaseLLMProvider(ABC):
    """Abstract interface for LLM synthesis in ContractLens."""

    is_live: bool = True

    @property
    def name(self) -> str:
        return type(self).__name__

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str, purpose: str = "answer") -> str:
        """Generate response string from system and user prompt."""
        pass


class FakeLLMProvider(BaseLLMProvider):
    """Deterministic, zero-cost fake provider for unit tests and offline evaluation."""

    is_live = False

    def __init__(self, canned_responses: Optional[Dict[str, str]] = None, default_mode: str = "smart_mock"):
        self.canned_responses = canned_responses or {}
        self.default_mode = default_mode
        self.call_history: List[Dict[str, str]] = []

    def set_response_for_query(self, query: str, response_json: str):
        self.canned_responses[query.strip().lower()] = response_json

    GENERAL_DEFINITIONS: Dict[str, str] = {
        "msa": "A Master Services Agreement (MSA) is a contract that establishes the overarching terms, conditions, and legal framework governing future transactions, work orders, or Statements of Work (SOWs) between parties.",
        "master services agreement": "A Master Services Agreement (MSA) is a contract that establishes the overarching terms, conditions, and legal framework governing future transactions, work orders, or Statements of Work (SOWs) between parties.",
        "nda": "A Non-Disclosure Agreement (NDA) is a legally binding contract in which parties agree not to disclose confidential information shared during business negotiations or operational partnerships.",
        "non-disclosure agreement": "A Non-Disclosure Agreement (NDA) is a legally binding contract in which parties agree not to disclose confidential information shared during business negotiations or operational partnerships.",
        "sow": "A Statement of Work (SOW) is a transactional document under an MSA that details the specific project scope, deliverables, timelines, milestones, and fees.",
        "statement of work": "A Statement of Work (SOW) is a transactional document under an MSA that details the specific project scope, deliverables, timelines, milestones, and fees.",
        "indemnification": "Indemnification is a contractual commitment where one party agrees to compensate and protect the other party against specified losses, liabilities, damages, or third-party legal claims.",
        "governing law": "A governing law clause designates which jurisdiction's laws will interpret the contract and control in the event of any dispute.",
        "force majeure": "Force majeure frees both parties from liability or contractual obligations when an extraordinary event or circumstance beyond their control (e.g., war, natural disaster, strike) prevents performance.",
        "sla": "A Service Level Agreement (SLA) defines the expected quality, uptime, responsiveness, and performance metrics that a service provider must deliver.",
    }

    def generate(self, system_prompt: str, user_prompt: str, purpose: str = "answer") -> str:
        self.call_history.append({"system": system_prompt, "user": user_prompt})

        # Check canned responses
        for query_key, resp in self.canned_responses.items():
            if query_key in user_prompt.lower():
                return resp

        # General definitions: only for purely definitional questions such as
        # "What is an NDA?" or "Define force majeure" - never for questions about a
        # specific contract ("What is the governing law of the Access MSA?").
        q_text = user_prompt.split("USER QUESTION:")[-1].split("\n")[0].strip().lower() if "USER QUESTION:" in user_prompt else user_prompt.lower()
        term = definitional_term(q_text)
        if term and term in self.GENERAL_DEFINITIONS:
            return json.dumps({"answer": self.GENERAL_DEFINITIONS[term], "claims": []})

        # Check for unanswerable signals or insufficient evidence
        if "no relevant contractual evidence found" in user_prompt.lower():
            return json.dumps({
                "answer": "The available contract evidence does not establish this.",
                "claims": []
            })

        # Smart mock: scans evidence blocks to formulate a grounded response referencing the matching evidence ID
        evidence_pattern = re.findall(r"\[(E\d+)\][^\n]*\n(.*?)(?=\n\[E\d+\]|\n===|$)", user_prompt, re.DOTALL)
        if evidence_pattern:
            question_part = user_prompt.split("QUESTION:")[-1].split("\n")[0].strip().lower() if "QUESTION:" in user_prompt else ""
            q_keywords = [w for w in re.findall(r"\b[a-zA-Z]{3,}\b", question_part) if w not in {"what", "which", "when", "where", "how", "the", "and", "for", "with", "this", "that", "does", "agreement", "contract"}]

            scored_matches = []
            for eid, ev_text in evidence_pattern:
                ev_lines = [l.strip() for l in ev_text.split("\n") if len(l.strip()) > 25]
                for line in ev_lines:
                    line_lower = line.lower()
                    score = sum(1 for kw in q_keywords if kw in line_lower)
                    # One shared word is not evidence that a line answers the question:
                    # with a longer question, require at least two before quoting it.
                    if score >= (2 if len(q_keywords) >= 4 else 1):
                        # Clean up punctuation
                        clean_line = line.strip().strip("-*• ")
                        if len(clean_line) > 30:
                            scored_matches.append((score, eid, clean_line))

            scored_matches.sort(key=lambda x: x[0], reverse=True)

            if scored_matches:
                selected_lines = []
                claims_list = []
                seen_texts = set()

                for score, eid, line in scored_matches[:4]:
                    # Extract complete meaningful clause statement, avoiding split on abbreviations like 'i.e.', 'e.g.', 'No.'
                    clean = line.strip().strip("-*• ")
                    # If line has multiple sentences, take the first complete one that is at least 30 chars
                    sentences = [s.strip() for s in re.split(r"(?<=[a-zA-Z0-9”\')\]])\.\s+", clean) if len(s.strip()) > 20]
                    sentence = sentences[0] if sentences else clean
                    if sentence and sentence not in seen_texts:
                        seen_texts.add(sentence)
                        if not sentence.endswith((".", ";", ":")):
                            sentence += "."
                        selected_lines.append(f"{sentence}")
                        claims_list.append({
                            "text": sentence,
                            "evidence_ids": [eid]
                        })

                if selected_lines:
                    answer_text = "\n\n".join(selected_lines)
                    return json.dumps({
                        "answer": answer_text,
                        "claims": claims_list
                    })

            # General / Conversational Overview fallback:
            # If user asks broad question ("what is the contract about", "summarize", "tell me about it")
            # and evidence spans exist, synthesize key identifying clauses rather than refusing.
            is_broad_overview = any(w in question_part for w in ["about", "summary", "summarize", "overview", "explain", "details", "scope", "cover", "tell me", "what is this"])
            if is_broad_overview or not q_keywords:
                top_overview_lines = []
                claims_list = []
                for eid, ev_text in evidence_pattern[:5]:
                    ev_lines = [l.strip().strip("-*• ") for l in ev_text.split("\n") if len(l.strip()) >= 25]
                    if ev_lines:
                        best_line = ev_lines[0]
                        sentences = [s.strip() for s in re.split(r"(?<=[a-zA-Z0-9”\')\]])\.\s+", best_line) if len(s.strip()) > 20]
                        sentence = sentences[0] if sentences else best_line
                        if not sentence.endswith((".", ";", ":")):
                            sentence += "."
                        top_overview_lines.append(f"{sentence}")
                        claims_list.append({"text": sentence, "evidence_ids": [eid]})

                if top_overview_lines:
                    intro = "Based on the contractual evidence, this agreement establishes the following core provisions and operational terms:"
                    answer_text = f"{intro}\n\n" + "\n\n".join(top_overview_lines)
                    return json.dumps({
                        "answer": answer_text,
                        "claims": claims_list
                    })

        return json.dumps({
            "answer": "The available contract evidence does not establish this.",
            "claims": []
        })


_DEFINITION_PATTERNS = (
    r"^(?:what\s+is|what's|whats)\s+(?:a|an)\s+(.+?)\??$",
    r"^(?:what\s+is|what's)\s+(force majeure|indemnification|governing law|indemnity)\??$",
    r"^define\s+(?:a|an|the)?\s*(.+?)\??$",
    r"^what\s+does\s+(?:a|an|the)?\s*(.+?)\s+mean\??$",
    r"^(?:meaning|definition)\s+of\s+(?:a|an|the)?\s*(.+?)\??$",
)


def definitional_term(question: str) -> Optional[str]:
    """Return the term if `question` only asks for a general definition, else None."""
    q = re.sub(r"\s+", " ", question.strip().lower())
    for pat in _DEFINITION_PATTERNS:
        m = re.match(pat, q)
        if m:
            term = m.group(1).strip(" ?.")
            if len(term.split()) <= 4:
                return term
    return None


class GeminiLLMProvider(BaseLLMProvider):
    """Production provider using Google Gemini API if GEMINI_API_KEY is available."""

    def __init__(self, model_name: str = "gemini-1.5-flash", api_key: Optional[str] = None):
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")

    def generate(self, system_prompt: str, user_prompt: str, purpose: str = "answer") -> str:
        if not self.api_key:
            raise LLMUnavailableError("GEMINI_API_KEY not found in environment.")

        # Lazy import google.genai to avoid mandatory external dependency in tests
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=self.api_key)
            response = client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    temperature=0.0,
                )
            )
            return response.text
        except ImportError:
            import google.generativeai as genai_legacy
            genai_legacy.configure(api_key=self.api_key)
            model = genai_legacy.GenerativeModel(
                model_name=self.model_name,
                system_instruction=system_prompt,
                generation_config={"response_mime_type": "application/json", "temperature": 0.0}
            )
            resp = model.generate_content(user_prompt)
            return resp.text


def get_default_llm_provider() -> BaseLLMProvider:
    """Factory creating the best available production LLM provider.

    Precedence:
    1. NvidiaNIMProvider (if NVIDIA_API_KEY is present or LLM_PROVIDER=nvidia)
    2. GeminiLLMProvider (if GEMINI_API_KEY is present or LLM_PROVIDER=gemini)
    3. FakeLLMProvider (offline deterministic mode)
    """
    provider_type = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if provider_type in ("none", "offline", "fake", "deterministic"):
        return FakeLLMProvider()

    if provider_type == "nvidia" or os.environ.get("NVIDIA_API_KEY"):
        try:
            from src.rag.nvidia_provider import NvidiaNIMProvider
            return NvidiaNIMProvider()
        except Exception:
            pass

    if provider_type == "gemini" or os.environ.get("GEMINI_API_KEY"):
        try:
            return GeminiLLMProvider()
        except Exception:
            pass

    return FakeLLMProvider()


class CandidateAnswer:
    """Result of answer synthesis (before verification)."""

    __slots__ = ("answer_text", "claims", "evidence_map", "latency_ms", "answer_mode", "provider", "error")

    def __init__(self, answer_text, claims, evidence_map, latency_ms, answer_mode, provider, error=None):
        self.answer_text = answer_text
        self.claims = claims
        self.evidence_map = evidence_map
        self.latency_ms = latency_ms
        self.answer_mode = answer_mode  # "llm" | "offline" | "fallback"
        self.provider = provider
        self.error = error


class GroundedAnswerGenerator:
    """Orchestrates structured LLM answer generation from an EvidenceBundle."""

    def __init__(self, provider: BaseLLMProvider, fallback: Optional[BaseLLMProvider] = None):
        self.provider = provider
        self.fallback = fallback or FakeLLMProvider()

    def generate_candidate_answer(
        self,
        query: str,
        bundle: EvidenceBundle,
    ) -> Tuple[str, List[GroundedClaim], Dict[str, EvidenceSpan], float]:
        """Backward-compatible tuple form of `generate`."""
        c = self.generate(query, bundle)
        return c.answer_text, c.claims, c.evidence_map, c.latency_ms

    def generate(self, query: str, bundle: EvidenceBundle) -> CandidateAnswer:
        start_time = time.perf_counter()
        formatted_evidence, evidence_map = format_evidence_for_prompt(bundle, query=query)
        user_prompt = build_rag_user_prompt(query, formatted_evidence)

        mode = "llm" if getattr(self.provider, "is_live", True) else "offline"
        error = None
        try:
            raw_output = self.provider.generate(SYSTEM_GROUNDING_PROMPT, user_prompt)
            if mode == "llm" and not _has_answer_json(raw_output):
                # Free text instead of the answer object (usually the model thinking
                # aloud). Ask once more; if it still is not an answer, do not present it.
                raw_output = self.provider.generate(SYSTEM_GROUNDING_PROMPT, user_prompt)
                if not _has_answer_json(raw_output):
                    raise LLMUnavailableError("model did not return an answer object")
        except Exception as e:  # live LLM unavailable: answer extractively and say so
            error = f"{type(e).__name__}: {e}"[:300]
            mode = "fallback"
            raw_output = self.fallback.generate(SYSTEM_GROUNDING_PROMPT, user_prompt)

        answer_text, claims = parse_answer_payload(raw_output)
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        return CandidateAnswer(answer_text, claims, evidence_map, latency_ms, mode,
                               getattr(self.provider, "name", type(self.provider).__name__), error)


def _has_answer_json(raw_output: str) -> bool:
    return bool(re.search(r'"answer"\s*:', raw_output or ""))


def parse_answer_payload(raw_output: str) -> Tuple[str, List[GroundedClaim]]:
    """Parse the model's JSON answer; tolerate fences, preambles and truncation."""
    answer_text = ""
    claims: List[GroundedClaim] = []
    parsed = None
    try:
        from src.rag.nvidia_provider import extract_json_object
        obj = extract_json_object(raw_output, required_key="answer")
        if obj:
            parsed = json.loads(obj)
    except Exception:
        parsed = None

    if isinstance(parsed, dict):
        answer_text = str(parsed.get("answer", "")).strip()
        for idx, c in enumerate(parsed.get("claims", []) or [], start=1):
            if isinstance(c, dict):
                text = str(c.get("text", "")).strip()
                eids = c.get("evidence_ids", []) or []
            elif isinstance(c, str):
                text = c.strip()
                eids = re.findall(r"\[(E\d+)\]", text)
            else:
                continue
            if text:
                clean = [str(e).replace("[", "").replace("]", "").strip().upper() for e in eids if str(e).strip()]
                claims.append(GroundedClaim(claim_id=f"claim_{idx}", text=text, evidence_ids=clean))
    else:
        raw = (raw_output or "").strip()
        m = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)', raw)
        if m:
            try:
                answer_text = json.loads(f'"{m.group(1)}"')
            except Exception:
                answer_text = m.group(1).replace('\\"', '"').replace("\\n", "\n")
            if not raw.rstrip().endswith("}"):  # the reply stopped mid-object: say so
                answer_text = answer_text.rstrip() + "\n\n_(This answer reached the length limit and may be incomplete.)_"
        else:
            answer_text = raw

    # Claims cited inline only ("... [E2]") when the claims array is missing
    if not claims and answer_text:
        for s_idx, sent in enumerate(re.split(r"(?<=[.!?])\s+", answer_text), start=1):
            inline = re.findall(r"\[(E\d+)\]", sent)
            if inline:
                claims.append(GroundedClaim(claim_id=f"claim_{s_idx}", text=re.sub(r"\s*\[E\d+\]", "", sent).strip(),
                                            evidence_ids=sorted({e.upper() for e in inline})))

    answer_text = re.sub(r"\s*\[E\d+\]", "", answer_text or "").strip()
    return answer_text, claims
