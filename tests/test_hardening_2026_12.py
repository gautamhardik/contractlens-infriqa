"""Regression tests for the December 2026 hardening pass.

Each test pins one defect found in docs/CONTRACTLENS_DEEP_AUDIT.md.
"""
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Depends
from fastapi.testclient import TestClient

from src.api import auth
from src.catalog.doc_resolver import resolve_document, resolve_documents
from src.rag.generator import definitional_term, FakeLLMProvider, GroundedAnswerGenerator, LLMUnavailableError, BaseLLMProvider
from src.rag.models import ClaimVerificationStatus, GroundedClaim, VerificationReport
from src.rag.verifier import ClaimVerifier, decide_grounding_status


# --- Auth (C7) -----------------------------------------------------------------

def _app():
    app = FastAPI()

    @app.get("/read", dependencies=[Depends(auth.require_role("viewer"))])
    def read():
        return {"ok": True}

    @app.post("/write", dependencies=[Depends(auth.require_role("admin"))])
    def write():
        return {"ok": True}

    return TestClient(app)


def test_keys_required_when_configured(monkeypatch):
    monkeypatch.setenv("CONTRACTLENS_API_KEYS", "viewkey:viewer,adminkey:admin")
    c = _app()
    assert c.get("/read").status_code == 401
    assert c.get("/read", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/read", headers={"X-API-Key": "viewkey"}).status_code == 200
    assert c.post("/write", headers={"X-API-Key": "viewkey"}).status_code == 403
    assert c.post("/write", headers={"Authorization": "Bearer adminkey"}).status_code == 200


def test_anonymous_is_viewer_by_default(monkeypatch):
    monkeypatch.delenv("CONTRACTLENS_API_KEYS", raising=False)
    monkeypatch.delenv("CONTRACTLENS_API_KEY", raising=False)
    monkeypatch.delenv("CONTRACTLENS_ANON_ROLE", raising=False)
    c = _app()
    assert c.get("/read").status_code == 200
    assert c.post("/write").status_code == 403


def test_production_refuses_without_keys(monkeypatch):
    monkeypatch.setenv("CONTRACTLENS_ENV", "production")
    monkeypatch.delenv("CONTRACTLENS_API_KEYS", raising=False)
    monkeypatch.delenv("CONTRACTLENS_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        auth.check_production_auth()


def test_rate_limit_is_per_client():
    rl = auth.RateLimiter(requests_per_minute=2)
    assert rl.is_allowed("a") and rl.is_allowed("a")
    assert not rl.is_allowed("a")
    assert rl.is_allowed("b")


# --- Grounding status (C3) -----------------------------------------------------

def _report(**kw):
    return VerificationReport(**kw)


def test_zero_claims_is_never_supported():
    status, insufficient = decide_grounding_status("The governing law is Delaware.", _report(total_claims=0))
    assert status == ClaimVerificationStatus.UNSUPPORTED and not insufficient


def test_definition_without_claims_is_general_knowledge():
    status, _ = decide_grounding_status("An NDA is ...", _report(total_claims=0), is_definition=True)
    assert status == ClaimVerificationStatus.GENERAL_KNOWLEDGE


def test_refusal_is_insufficient():
    status, insufficient = decide_grounding_status("The available contract evidence does not establish this.", _report(total_claims=0))
    assert status == ClaimVerificationStatus.INSUFFICIENT_EVIDENCE and insufficient


def test_all_claims_supported_required_for_supported():
    assert decide_grounding_status("x", _report(total_claims=2, supported_claims=2))[0] == ClaimVerificationStatus.SUPPORTED
    assert decide_grounding_status("x", _report(total_claims=2, supported_claims=1, unsupported_claims=1))[0] == ClaimVerificationStatus.PARTIALLY_SUPPORTED


def test_empty_claim_list_is_not_fully_grounded():
    assert ClaimVerifier.verify_all_claims([], {}).is_fully_grounded is False


def test_claim_without_citation_is_not_supported():
    res = ClaimVerifier.verify_claim(GroundedClaim(claim_id="c", text="Delaware law governs.", evidence_ids=[]), {})
    assert not res.is_supported


# --- Definitions (C4) ----------------------------------------------------------

@pytest.mark.parametrize("q,term", [
    ("what is an nda?", "nda"),
    ("define force majeure", "force majeure"),
    ("what is the governing law of the access-e*trade msa?", None),
    ("what is the effective date of the original access msa?", None),
])
def test_definitional_term(q, term):
    assert definitional_term(q) == term


def test_contract_question_does_not_get_canned_definition():
    prov = FakeLLMProvider()
    out = prov.generate("", "No relevant contractual evidence found.\nUSER QUESTION: What is the governing law of the Access MSA?\n")
    assert "Master Services Agreement (MSA) is a contract" not in out


# --- Silent LLM fallback (C2) --------------------------------------------------

class _DownProvider(BaseLLMProvider):
    def generate(self, system_prompt, user_prompt, purpose="answer"):
        raise LLMUnavailableError("HTTP 410: model retired")


def test_llm_failure_is_labelled_fallback():
    from src.evidence.models import EvidenceBundle
    gen = GroundedAnswerGenerator(_DownProvider())
    bundle = EvidenceBundle(query="q", retrieved_chunks=[], evidence_spans=[], citations=[],
                            validation_reports=[], is_fully_valid=False, total_spans=0, valid_citations_count=0)
    cand = gen.generate("What is the payment term?", bundle)
    assert cand.answer_mode == "fallback"
    assert "410" in (cand.error or "")


# --- Document resolution (R1) --------------------------------------------------

def _catalog():
    docs = {
        "doc_02": SimpleNamespace(filename="Access–E-TRADE Amendment.pdf"),
        "doc_03": SimpleNamespace(filename="Access–E-TRADE MSA.pdf"),
        "doc_11": SimpleNamespace(filename="Software License Agreement – ACCESS.pdf"),
        "doc_01": SimpleNamespace(filename="AMX–Best Circuit Boards Supply Agreement.pdf"),
    }
    parties = {
        "doc_02": ("Access Worldwide Communications, Inc.", "E*TRADE Financial Corporation"),
        "doc_03": ("Access Worldwide Communications, Inc.", "E*TRADE Financial Corporation"),
        "doc_11": ("Access Corp",),
        "doc_01": ("AMX, LLC", "Best Circuit Boards, Inc."),
    }
    return SimpleNamespace(documents=docs, parties=parties)


@pytest.mark.parametrize("q,expected", [
    ("What is the governing law of the Access-E*TRADE Master Services Agreement?", "doc_03"),
    ("What is the effective date of the original Access-E*TRADE MSA?", "doc_03"),
    ("How did the Access-E*TRADE Amendment modify the payment provisions?", "doc_02"),
    ("Who is the parent guarantor in the AMX Supply Agreement?", "doc_01"),
])
def test_resolve_document(q, expected):
    assert resolve_document(q, _catalog()) == expected


def test_ambiguous_question_does_not_guess():
    assert resolve_document("What are the payment terms?", _catalog()) is None


def test_cross_contract_question_returns_both():
    got = resolve_documents("Compare notice windows in the Access-E*TRADE MSA and the AMX supply agreement", _catalog())
    assert "doc_03" in got and "doc_01" in got


# --- Retired model fails over to a listed fallback ----------------------------

def _provider_with_models(monkeypatch, gone, fallbacks):
    import io
    import urllib.error
    from src.rag.nvidia_provider import NvidiaNIMProvider

    monkeypatch.setenv("NVIDIA_FALLBACK_MODELS", ",".join(fallbacks))
    prov = NvidiaNIMProvider(api_key="k", model_name="old/model")
    used = []

    def fake_post(payload):
        used.append(payload["model"])
        if payload["model"] in gone:
            raise urllib.error.HTTPError("u", 410, "Gone", {}, io.BytesIO(b"end of life"))
        return {"choices": [{"message": {"content": "{}"}}]}

    monkeypatch.setattr(prov, "_post", fake_post)
    return prov, used


def test_retired_model_fails_over(monkeypatch):
    prov, used = _provider_with_models(monkeypatch, {"old/model"}, ["new/model"])
    assert prov.generate("s", "u") == "{}"
    assert used == ["old/model", "new/model"]
    assert prov.model_name == "new/model" and prov.configured_model == "old/model"
    assert "410" in prov.failover_reason
    prov.generate("s", "u")
    assert used[-1] == "new/model"  # stays on the working model


def test_no_fallback_left_raises(monkeypatch):
    prov, used = _provider_with_models(monkeypatch, {"old/model", "new/model"}, ["new/model"])
    with pytest.raises(LLMUnavailableError):
        prov.generate("s", "u")
    assert used == ["old/model", "new/model"]


# --- Parse cache (C6) ----------------------------------------------------------

def test_parse_cache_roundtrip(tmp_path, monkeypatch):
    from pathlib import Path
    from src.api import corpus_store
    monkeypatch.setenv("CONTRACTLENS_CACHE_DIR", str(tmp_path))
    pdf = sorted(Path("Data/raw").glob("*.pdf"))[0]
    ing = corpus_store.CorpusIngestor()
    first, cached1 = ing.reconstruct(pdf, "doc_99")
    second, cached2 = ing.reconstruct(pdf, "doc_99")
    assert not cached1 and cached2
    assert first.model_dump() == second.model_dump()


# --- Embeddings tolerate content-filter refusals (found in live run) -----------

def test_embedding_index_survives_rejected_chunk(tmp_path):
    import numpy as np
    from src.retrieval.neural_dense import NvidiaEmbeddingRetriever, EmbeddingUnavailableError

    class FakeEmb(NvidiaEmbeddingRetriever):
        def _embed(self, texts, input_type):
            if any("BLOCKED" in t for t in texts):
                raise EmbeddingUnavailableError("HTTP 422: input rejected by content safety screening")
            return np.ones((len(texts), 4), dtype=np.float32) / 2.0

    chunks = [SimpleNamespace(text=f"clause {i}", document_id="doc_01", chunk_id=f"c{i}") for i in range(5)]
    chunks.append(SimpleNamespace(text="BLOCKED " * 3 + "x" * 50, document_id="doc_01", chunk_id="bad"))
    r = FakeEmb(api_key="k", cache_dir=tmp_path)
    r.index(chunks)
    assert r.matrix.shape == (6, 4)
    assert np.any(r.matrix[-1])  # recovered from the half without the refused text
