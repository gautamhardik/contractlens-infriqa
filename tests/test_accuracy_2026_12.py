"""Regression tests for the answer-quality defects fixed on 2026-12-05.

Each test pins a general mechanism, not a benchmark question.
"""
import io
import re
import urllib.error
from types import SimpleNamespace

import pytest

from src.agent.agent import ROLE_ASSERTION
from src.agent.executor import merge_grounding_spans
from src.catalog.catalog import ContractCatalog
from src.catalog.doc_resolver import plausible_documents, resolve_document
from src.rag.generator import BaseLLMProvider, GroundedAnswerGenerator, LLMUnavailableError


def _span(block, text, chunk=None):
    return SimpleNamespace(document_id="doc_01", page_number=1, block_id=block, raw_text=text,
                           metadata={"source_chunk_id": chunk} if chunk else {})


def _catalog():
    docs = {
        "doc_01": SimpleNamespace(filename="Northwind–Contoso Amendment.pdf"),
        "doc_02": SimpleNamespace(filename="Northwind–Contoso MSA.pdf"),
        "doc_03": SimpleNamespace(filename="Software License Agreement – NORTHWIND.pdf"),
        "doc_04": SimpleNamespace(filename="Data Processing Agreement provisions.pdf"),
        "doc_05": SimpleNamespace(filename="Fabrikam Supply Agreement.pdf"),
        "doc_06": SimpleNamespace(filename="Tailspin Lease.pdf"),
    }
    parties = {
        "doc_01": ("Northwind Traders, Inc", "Contoso Corporation"),
        "doc_02": ("Northwind Traders, Inc", "Contoso Corporation"),
        "doc_03": ("Northwind Co., Ltd", "Adventure Works, Inc"),
        "doc_04": ("Litware, Inc", "Proseware Limited"),
        "doc_05": ("Fabrikam, LLC", "Wingtip Toys, Inc"),
        "doc_06": ("Tailspin Toys, Inc",),
    }
    return ContractCatalog.from_test_fixture(parties=parties, documents=docs)


# --- Evidence merge: the retrieved clause must reach the model ------------------

def test_block_cited_as_structured_fact_stays_in_its_passage():
    clause = _span("b06", "3.1 The initial term shall terminate twelve months later.", chunk="chk_3")
    rest = _span("b07", "3.2 Renewal.", chunk="chk_3")
    fact = _span("b06", "3.1 The initial term shall terminate twelve months later.")
    merged = merge_grounding_spans([fact, clause, rest], [clause, rest])
    assert merged == [clause, rest]  # duplicate fact dropped, passage intact


def test_structured_fact_with_its_own_text_is_kept():
    clause = _span("b06", "Payment is due within thirty days.", chunk="chk_5")
    fact = _span("b06", "Contract: payment_terms = Net 30")
    assert merge_grounding_spans([fact, clause], [clause]) == [fact, clause]


# --- Which contract is the question about ---------------------------------------

def test_possessive_party_name_resolves():
    assert resolve_document("What are Fabrikam's delivery obligations?", _catalog()) == "doc_05"


def test_party_name_outweighs_a_loosely_named_file():
    # The file is named after a different document type; the party still identifies it.
    assert resolve_document("What is the effective date of the Litware license agreement?", _catalog()) == "doc_04"


def test_amendment_and_parent_are_both_candidates():
    q = "What effect does the Northwind-Contoso Amendment have on the original Agreement?"
    assert set(plausible_documents(q, _catalog())) == {"doc_01", "doc_02"}


def test_incidental_words_do_not_narrow_the_search():
    assert plausible_documents("What are the audit rights under Section 20?", _catalog()) == []


# --- Planner cannot choose the contract ------------------------------------------

def test_planner_filter_is_replaced_by_resolved_scope():
    from src.agent import agent as agent_mod
    from src.agent.models import AgentRouteCategory, ToolCall

    class GuessingPlanner:
        def plan(self, query, route, route_params):
            return [ToolCall(tool_name="search_contract_evidence",
                             arguments={"query": query, "top_k": 5, "filter_doc_ids": ["doc_06"]}, call_id="c1")]

    seen = {}

    class StubExecutor:
        def execute_plan(self, query, route, plan_calls, context, step_callback=None):
            seen["calls"] = plan_calls
            return SimpleNamespace(metadata={})

    ag = agent_mod.ContractAgent.__new__(agent_mod.ContractAgent)
    ag.planner, ag.executor, ag.intel_map = GuessingPlanner(), StubExecutor(), {}
    ag.context = SimpleNamespace(documents={}, intelligences={}, catalog=None)
    ag.process_query("What does Section 20 say about Northwind's audit rights?", catalog=_catalog())
    filters = [c.arguments.get("filter_doc_ids") for c in seen["calls"] if c.tool_name == "search_contract_evidence"]
    assert filters and all(f is None or "doc_06" not in f for f in filters)
    assert AgentRouteCategory  # imported for readability of the route enum in failures


# --- Role premise -----------------------------------------------------------------

@pytest.mark.parametrize("q", [
    "what are fabrikam's obligations as the supplier?",
    "does wingtip have customer obligations under the agreement?",
    "is contoso designated as a reseller?",
])
def test_role_assertions_trigger_party_definition_lookup(q):
    assert re.search(ROLE_ASSERTION, q)


def test_plain_questions_are_not_role_assertions():
    assert not re.search(ROLE_ASSERTION, "what is the governing law of the agreement?")


# --- Cover-page parties -------------------------------------------------------------

def test_parties_on_separate_cover_page_lines_are_extracted():
    from src.ingestion.extractor import ContractIntelligenceExtractor

    from src.models.canonical import BoundingBox, EvidenceReference

    def blk(text):
        ref = EvidenceReference(document_id="doc_01", filename="x.pdf", page_number=1, block_id="b",
                                bbox=BoundingBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0))
        return SimpleNamespace(normalized_text=text, page_number=1, to_evidence_ref=lambda filename: ref)

    blocks = [blk("EXCLUSIVE LICENSE AGREEMENT"), blk("BY AND BETWEEN"), blk("LITWARE, INC."),
              blk("AND"), blk("PROSEWARE (NO. 3) LIMITED"), blk("DATED AS OF March 30, 2023")]
    parties = ContractIntelligenceExtractor()._extract_parties(SimpleNamespace(filename="x.pdf"), blocks)
    assert [p.name for p in parties] == ["LITWARE, INC.", "PROSEWARE (NO. 3) LIMITED"]


# --- Model reasoning is never shown as the answer -----------------------------------

def test_reasoning_only_reply_is_not_returned(monkeypatch):
    from src.rag.nvidia_provider import NvidiaNIMProvider

    monkeypatch.setenv("NVIDIA_FALLBACK_MODELS", "")
    prov = NvidiaNIMProvider(api_key="k", model_name="m")
    thinking_off = []

    def fake_post(payload):
        thinking_off.append("chat_template_kwargs" in payload)
        return {"choices": [{"message": {"content": "", "reasoning_content": "The user is asking about..."}}]}

    monkeypatch.setattr(prov, "_post", fake_post)
    with pytest.raises(LLMUnavailableError):
        prov.generate("s", "u")
    assert thinking_off == [False, True]  # one retry with reasoning switched off


def test_reasoning_only_reply_recovers_without_reasoning(monkeypatch):
    from src.rag.nvidia_provider import NvidiaNIMProvider

    monkeypatch.setenv("NVIDIA_FALLBACK_MODELS", "")
    prov = NvidiaNIMProvider(api_key="k", model_name="m")

    def fake_post(payload):
        if "chat_template_kwargs" in payload:
            return {"choices": [{"message": {"content": '{"answer": "ok"}'}}]}
        return {"choices": [{"message": {"content": "", "reasoning_content": "thinking..."}}]}

    monkeypatch.setattr(prov, "_post", fake_post)
    assert prov.generate("s", "u") == '{"answer": "ok"}'


def test_model_without_reasoning_switch_still_answers(monkeypatch):
    from src.rag.nvidia_provider import NvidiaNIMProvider

    monkeypatch.setenv("NVIDIA_FALLBACK_MODELS", "")
    monkeypatch.setenv("NVIDIA_THINKING", "off")
    prov = NvidiaNIMProvider(api_key="k", model_name="m")

    def fake_post(payload):
        if "chat_template_kwargs" in payload:
            raise urllib.error.HTTPError("u", 400, "Bad Request", {}, io.BytesIO(b"unknown field"))
        return {"choices": [{"message": {"content": '{"answer": "ok"}'}}]}

    monkeypatch.setattr(prov, "_post", fake_post)
    assert prov.generate("s", "u") == '{"answer": "ok"}'


def test_free_text_reply_is_labelled_fallback():
    class Rambling(BaseLLMProvider):
        is_live = True
        name = "rambling"
        calls = 0

        def generate(self, system_prompt, user_prompt, purpose="answer"):
            Rambling.calls += 1
            return "The user is asking about duties. Let me review the evidence."

    bundle = SimpleNamespace(evidence_spans=[])
    out = GroundedAnswerGenerator(Rambling()).generate("What are the duties?", bundle)
    assert out.answer_mode == "fallback" and Rambling.calls == 2
    assert "The user is asking" not in out.answer_text


def test_cut_off_reply_is_retried_with_more_room(monkeypatch):
    from src.rag.nvidia_provider import NvidiaNIMProvider

    monkeypatch.setenv("NVIDIA_FALLBACK_MODELS", "")
    prov = NvidiaNIMProvider(api_key="k", model_name="m")
    budgets = []

    def fake_post(payload):
        budgets.append(payload["max_tokens"])
        done = payload["max_tokens"] > prov.max_tokens
        return {"choices": [{"finish_reason": "stop" if done else "length",
                             "message": {"content": '{"answer": "full"}' if done else '{"answer": "hal'}}]}

    monkeypatch.setattr(prov, "_post", fake_post)
    assert prov.generate("s", "u") == '{"answer": "full"}'
    assert budgets == [prov.max_tokens, prov.max_tokens * 2]


def test_truncated_answer_says_it_is_incomplete():
    from src.rag.generator import parse_answer_payload

    text, _ = parse_answer_payload('{"answer": "The supplier must deliver the goods and')
    assert text.startswith("The supplier must deliver") and "may be incomplete" in text
    complete, _ = parse_answer_payload('{"answer": "Net 30.", "claims": []}')
    assert "incomplete" not in complete


def test_extractive_fallback_does_not_quote_on_one_shared_word():
    from src.rag.generator import FakeLLMProvider

    prompt = ("=== EVIDENCE ===\n[E1] Document: x.pdf | Page: 1\n"
              "The Channel shall provide network connectivity to every terminal location.\n\n"
              "=== END ===\nQUESTION: Which arbitration body resolves disputes under the network agreement?\n")
    out = FakeLLMProvider().generate("s", prompt)
    assert "does not establish" in out


def test_question_about_amended_agreement_also_searches_its_amendment():
    from src.agent.agent import scope_for_query
    from src.agent.models import AgentRouteCategory

    cat = SimpleNamespace(documents=_catalog().documents, parties=_catalog().parties,
                          parent_child_candidates={"doc_01": "doc_02"})
    und = SimpleNamespace(target_document_id="doc_02")
    scope = scope_for_query("What is the current hourly rate?", und, cat, AgentRouteCategory.DIRECT_RETRIEVAL)
    assert scope == ["doc_02", "doc_01"]


@pytest.mark.parametrize("raw,expected", [
    (". Ltd", None),
    ("a Florida corporation", None),
    ("to the Chief Compliance Officer of Venerable Investment Advisers, LLC", None),
    ("1. SAI AU NO.2 PTY LTD", "SAI AU NO.2 PTY LTD"),
    ("2022 by Karman GP LLC", "Karman GP LLC"),
    ("a wholly-owned subsidiary of ACCESS Co., Ltd", "ACCESS Co., Ltd"),
    ("Turtle Beach Corporation", "Turtle Beach Corporation"),
])
def test_party_names_are_cleaned(raw, expected):
    from src.ingestion.extractor import ContractIntelligenceExtractor
    assert ContractIntelligenceExtractor()._clean_party_name(raw) == expected


def test_parties_in_a_plain_preamble_sentence_are_extracted():
    from src.ingestion.extractor import ContractIntelligenceExtractor
    from src.models.canonical import BoundingBox, EvidenceReference

    ref = EvidenceReference(document_id="doc_01", filename="x.pdf", page_number=1, block_id="b",
                            bbox=BoundingBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0))
    text = "This Consulting Agreement is entered into by and between Lakeshore Analytics, Inc. and Redwood Freight, LLC."
    blocks = [SimpleNamespace(normalized_text=text, page_number=1, to_evidence_ref=lambda filename: ref)]
    parties = ContractIntelligenceExtractor()._extract_parties(SimpleNamespace(filename="x.pdf"), blocks)
    assert [p.name for p in parties] == ["Lakeshore Analytics, Inc", "Redwood Freight, LLC"]


def test_service_provider_is_read_from_the_text_not_party_order():
    from src.catalog.catalog import LayeredRoleResolver

    text = ('This Agreement is between Northwind Traders, Inc ("NORTHWIND") and Contoso Corporation ("COMPANY"). '
            'NORTHWIND shall perform the Services. NORTHWIND agrees to provide trained agents. COMPANY shall pay the fees.')
    doc = SimpleNamespace(pages=[SimpleNamespace(blocks=[SimpleNamespace(normalized_text=text, is_sec_noise=False)])])
    provider = LayeredRoleResolver._provider_by_evidence(doc, text, "Northwind Traders, Inc", "Contoso Corporation")
    assert provider == "Northwind Traders, Inc"  # listed first, and still the provider


def test_gone_model_error_helper_is_http_error():
    # Guards the fixture style used by the failover tests in test_hardening_2026_12.py.
    assert isinstance(urllib.error.HTTPError("u", 410, "Gone", {}, io.BytesIO(b"")), Exception)
