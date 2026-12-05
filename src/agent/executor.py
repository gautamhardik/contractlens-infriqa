"""Agent Executor and Multi-Step Orchestrator for ContractLens (Phase 18).

Enforces execution invariants:
1. MAX_STEPS = 6, MAX_TOOL_CALLS = 6, MAX_RETRIES = 1
2. Provenance preservation: Every fact and evidence span is propagated to final verification
3. No private chain-of-thought in AgentTrace: Records tool inputs, outputs, and status only
4. Controlled grounding bridge: Synthesizes final answers exclusively through Phase 16 Grounded RAG
"""

import time
from typing import List, Dict, Any, Optional

from src.models.canonical import EvidenceReference
from src.evidence.models import EvidenceBundle, EvidenceSpan, EvidenceCitation
from src.rag.models import ClaimVerificationStatus, VerificationReport, GroundedAnswer
from src.agent.models import (
    ToolCall,
    ToolResult,
    ToolStatus,
    AgentStep,
    AgentTrace,
    AgentResponse,
    AgentRouteCategory,
)
from src.agent.tools import ToolRegistry, BuildGroundedAnswerArgs
from src.graph.query import QueryResultItem


def merge_grounding_spans(accumulated_spans: List[EvidenceSpan], passage_spans: List[EvidenceSpan]) -> List[EvidenceSpan]:
    """Structured-fact spans first, then every span of the retrieved passages.

    A structured span that only repeats a block already inside a retrieved passage is
    dropped: the passage carries the same text with its context. Doing it the other
    way round removed the block from its passage, and when the structured spans were
    then capped the clause that answered the question never reached the model.
    """
    passage_ids = {id(sp) for sp in passage_spans}
    passage_text = {
        (sp.document_id, sp.page_number, sp.block_id): (sp.raw_text or "").strip()
        for sp in passage_spans
    }
    merged: List[EvidenceSpan] = []
    seen = set()
    for sp in accumulated_spans:
        if id(sp) in passage_ids:
            continue
        key = (sp.document_id, sp.page_number, sp.block_id)
        text = (sp.raw_text or "").strip()
        if (key, text) in seen or (key in passage_text and text and text in passage_text[key]):
            continue
        seen.add((key, text))
        merged.append(sp)
    seen_passage = set()
    for sp in passage_spans:
        key = (sp.document_id, sp.page_number, sp.block_id)
        if key in seen_passage:
            continue
        seen_passage.add(key)
        merged.append(sp)
    return merged


class AgentExecutor:
    """Safe, bounded tool execution engine for ContractLens."""

    MAX_STEPS = 6
    MAX_TOOL_CALLS = 6
    MAX_RETRIES = 1

    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def execute_plan(
        self,
        query: str,
        route: AgentRouteCategory,
        plan_calls: List[ToolCall],
        context: Any = None,
        step_callback: Optional[Any] = None,
    ) -> AgentResponse:
        """Execute a list of planned tool calls under strict guardrails."""
        start_exec = time.perf_counter()
        steps: List[AgentStep] = []
        accumulated_evidence: List[EvidenceReference] = []
        accumulated_citations: List[EvidenceCitation] = []
        accumulated_spans: List[EvidenceSpan] = []
        active_bundle: Optional[EvidenceBundle] = None
        graph_results: List[QueryResultItem] = []

        calls_executed = 0
        step_number = 1

        for call in plan_calls:
            # Generate human-readable action label
            raw_summary = call.arguments.pop("_action_summary", None)
            if raw_summary:
                action_label = raw_summary
            elif call.tool_name == "search_contract_evidence":
                action_label = f"Searching evidence: '{call.arguments.get('query', query)[:45]}'"
            elif call.tool_name == "get_contract_details":
                action_label = f"Checking metadata for {call.arguments.get('document_id', 'contract')}"
            elif call.tool_name == "get_contract_obligations":
                action_label = f"Extracting obligations for {call.arguments.get('party_name') or 'parties'}"
            elif call.tool_name == "get_contract_timeline":
                action_label = f"Checking milestones & expiration for {call.arguments.get('document_id', 'contract')}"
            elif call.tool_name == "compare_contract_amendments":
                action_label = f"Comparing amendment {call.arguments.get('amendment_doc_id')} with parent {call.arguments.get('parent_doc_id')}"
            elif call.tool_name == "query_contract_graph":
                action_label = f"Traversing Knowledge Graph for {call.arguments.get('param', 'entities')}"
            else:
                action_label = f"Executing {call.tool_name}"

            if step_callback and callable(step_callback):
                try:
                    step_callback(call.tool_name, action_label)
                except Exception:
                    pass

            # Check hard limits
            if calls_executed >= self.MAX_TOOL_CALLS or step_number > self.MAX_STEPS:
                step = AgentStep(
                    step_number=step_number,
                    tool_call=call,
                    result=ToolResult(
                        call_id=call.call_id or f"call_{step_number}",
                        tool_name=call.tool_name,
                        status=ToolStatus.LIMIT_EXCEEDED,
                        error_message="Maximum tool execution limit exceeded."
                    ),
                    action_summary="Execution limit reached"
                )
                steps.append(step)
                break

            # Execute tool safely
            res: ToolResult = self.registry.execute_tool(call, context)
            calls_executed += 1

            # Accumulate evidence and citations
            if res.evidence:
                accumulated_evidence.extend(res.evidence)
            if res.citations:
                accumulated_citations.extend(res.citations)

            # Short-circuit for compare_documents: the tool builds a complete structured answer directly
            if res.tool_name == "compare_documents" and res.status == ToolStatus.SUCCESS and isinstance(res.output, dict) and "answer" in res.output:
                steps.append(AgentStep(step_number=step_number, tool_call=call, result=res))
                total_lat = (time.perf_counter() - start_exec) * 1000.0
                trace = AgentTrace(
                    query=query,
                    route=route,
                    steps=steps,
                    total_latency_ms=total_lat,
                    total_tool_calls=len(steps)
                )
                # Structured comparison built from extracted facts: it is only "supported"
                # when it carries citations to the source clauses.
                cmp_citations = list(res.citations or [])
                return AgentResponse(
                    query=query,
                    answer=res.output["answer"],
                    grounding_status=ClaimVerificationStatus.SUPPORTED if cmp_citations else ClaimVerificationStatus.UNSUPPORTED,
                    citations=cmp_citations,
                    trace=trace,
                    is_insufficient_evidence=False,
                    metadata={"total_steps": len(steps), "comparison": True, "answer_mode": "structured"}
                )

            # Check specific tool outputs
            if isinstance(res.output, EvidenceBundle):
                active_bundle = res.output
                accumulated_spans.extend(res.output.evidence_spans)
            elif isinstance(res.output, list) and res.output and isinstance(res.output[0], QueryResultItem):
                graph_results.extend(res.output)
                # Convert graph QueryResultItems to EvidenceSpans for grounding
                for item in res.output:
                    if item.evidence:
                        span = EvidenceSpan(
                            document_id=item.evidence.document_id,
                            filename=item.evidence.filename,
                            page_number=item.evidence.page_number,
                            block_id=item.evidence.block_id,
                            reading_order=0,
                            raw_text=f"{item.entity_label}: {item.matched_property} = {item.matched_value}",
                            normalized_text=f"{item.entity_label}: {item.matched_property} = {item.matched_value}",
                            bbox=item.evidence.bbox,
                            block_type="fact",
                            is_table=False
                        )
                        accumulated_spans.append(span)
            elif res.tool_name in ("get_contract_obligations", "get_contract_timeline", "get_contract_details", "get_contract_amendments", "compare_contract_amendments") and res.evidence:
                # Convert structured facts and commitments into evidence spans
                for idx, ev in enumerate(res.evidence):
                    # Attempt to resolve verbatim text from canonical document block
                    block_text = None
                    if context and hasattr(context, "documents"):
                        doc = context.documents.get(ev.document_id)
                        if doc:
                            for page in doc.pages:
                                if page.page_number == ev.page_number:
                                    for blk in page.blocks:
                                        if blk.block_id == ev.block_id:
                                            block_text = blk.raw_text
                                            break
                                    if block_text:
                                        break

                    if block_text:
                        span_text = block_text
                    else:
                        if isinstance(res.output, list) and idx < len(res.output):
                            item_dict = res.output[idx]
                            desc = item_dict.get("action") or item_dict.get("summary") or item_dict.get("description") or item_dict.get("title") or str(item_dict)
                        elif isinstance(res.output, dict):
                            desc = res.output.get("preserved_provisions_summary") or f"{res.output.get('contract_type')}: Payment terms {res.output.get('payment_terms')}, Governing law {res.output.get('governing_law')}"
                        else:
                            desc = "Contractual obligation or amendment modification"
                        span_text = f"{desc} in {ev.filename}"
                    
                    span = EvidenceSpan(
                        document_id=ev.document_id,
                        filename=ev.filename,
                        page_number=ev.page_number,
                        block_id=ev.block_id,
                        reading_order=0,
                        raw_text=span_text,
                        normalized_text=span_text,
                        bbox=ev.bbox,
                        block_type="fact",
                        is_table=False
                    )
                    accumulated_spans.append(span)

            steps.append(AgentStep(step_number=step_number, tool_call=call, result=res))
            step_number += 1

        # Synthesize final answer via build_grounded_answer tool.
        # Merge structured-fact spans (details, obligations, timeline, graph) with
        # retrieved clause spans; previously the structured spans were dropped
        # whenever a search had also run.
        grounding_bundle = None
        if active_bundle is not None:
            merged_spans = merge_grounding_spans(accumulated_spans, active_bundle.evidence_spans)
            grounding_bundle = active_bundle.model_copy(update={
                "evidence_spans": merged_spans,
                "total_spans": len(merged_spans),
            })
        if not grounding_bundle:
            # Assemble bundle from accumulated spans and citations
            grounding_bundle = EvidenceBundle(
                query=query,
                retrieved_chunks=[],
                evidence_spans=accumulated_spans,
                citations=accumulated_citations,
                validation_reports=[],
                is_fully_valid=bool(accumulated_spans) and all(c.is_valid for c in accumulated_citations),
                total_spans=len(accumulated_spans),
                valid_citations_count=len(accumulated_citations)
            )

        ground_call = ToolCall(
            tool_name="build_grounded_answer",
            arguments={"query": query, "evidence_bundle": grounding_bundle, "graph_results": graph_results},
            call_id="call_final_grounding"
        )
        ground_res: ToolResult = self.registry.execute_tool(ground_call, context)
        steps.append(AgentStep(step_number=step_number, tool_call=ground_call, result=ground_res))

        total_lat = (time.perf_counter() - start_exec) * 1000.0

        trace = AgentTrace(
            query=query,
            route=route,
            steps=steps,
            total_latency_ms=total_lat,
            total_tool_calls=len(steps)
        )

        final_grounded: Optional[GroundedAnswer] = ground_res.output if isinstance(ground_res.output, GroundedAnswer) else None

        if final_grounded:
            return AgentResponse(
                query=query,
                answer=final_grounded.answer_text,
                grounding_status=final_grounded.grounding_status,
                citations=final_grounded.citations,
                trace=trace,
                verification_report=final_grounded.verification_report,
                is_insufficient_evidence=final_grounded.is_insufficient_evidence,
                metadata={
                    "total_steps": len(steps),
                    "answer_mode": final_grounded.answer_mode,
                    # Extractive answers (no LLM, or the LLM failed) are verbatim quotes:
                    # the text is in the contract, but nothing checked that it answers
                    # the question. "supported" then only means "quoted accurately".
                    "answers_question_checked": final_grounded.answer_mode == "llm",
                    **{k: v for k, v in (ground_res.metadata or {}).items() if k in ("provider", "llm_error", "generation_latency_ms")},
                }
            )
        else:
            return AgentResponse(
                query=query,
                answer="The available contract evidence does not establish this.",
                grounding_status=ClaimVerificationStatus.INSUFFICIENT_EVIDENCE,
                citations=[],
                trace=trace,
                is_insufficient_evidence=True,
                metadata={"error": ground_res.error_message or "Grounding failure"}
            )
