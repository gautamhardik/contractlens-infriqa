"""Scored resolution of which contract(s) a question refers to.

The previous resolver returned the first document whose party name or filename
shared any token with the query. With several contracts sharing a counterparty
(e.g. "Access-E*TRADE MSA", "Access-E*TRADE Amendment", "Software License
Agreement - ACCESS") it either picked the wrong one or gave up, and retrieval then
ran over the whole corpus. This resolver scores every document with IDF-weighted
token overlap (filename + party names) plus document-type cues
(amendment vs. original, MSA, NDA, ...), and only commits when the winner is clear.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_GENERIC = {
    "agreement", "contract", "the", "and", "for", "with", "inc", "llc", "corp", "corporation", "ltd", "limited",
    "company", "pdf", "of", "a", "an", "to", "in", "on", "by", "between", "under", "this", "that", "what", "which",
    "who", "when", "how", "does", "is", "are", "was", "were", "do", "party", "parties", "terms", "term", "section",
    "clause", "provision", "provisions", "standard", "services", "service", "master", "first", "named",
}

# Document-type cue -> regex matched against the filename
_TYPE_CUES: Sequence[Tuple[str, str]] = (
    (r"\bmsa\b|master services", r"\bmsa\b|master services|master supply"),
    (r"\bnda\b|non-?disclosure", r"non-?disclosure|\bnda\b"),
    (r"\bsow\b|statement of work", r"\bsow\b"),
    (r"\bdpa\b|data processing", r"data processing"),
    (r"licen[cs]e", r"licen[cs]e"),
    (r"supply agreement|supplier", r"supply"),
    (r"partnership", r"partnership"),
)


PARTY_WEIGHT = 2.0


def _norm(text: str) -> str:
    text = text.lower().replace("*", "").replace("’", "'")
    text = re.sub(r"'s\b", "", text)  # "Access's books" must still match the party "Access"
    return re.sub(r"[^a-z0-9']+", " ", text)


def _tokens(text: str) -> Set[str]:
    return {t for t in _norm(text).split() if len(t) >= 3 and t not in _GENERIC}


def _is_amendment(filename: str) -> bool:
    return "amend" in filename.lower()


def rank_documents(query: str, catalog: Any) -> List[Tuple[str, float]]:
    """Return (document_id, score) sorted best-first; score 0 means no evidence."""
    docs: Dict[str, Any] = dict(getattr(catalog, "documents", {}) or {})
    if not docs:
        return []
    parties: Dict[str, Sequence[str]] = dict(getattr(catalog, "parties", {}) or {})

    doc_tokens: Dict[str, Set[str]] = {}
    party_tokens: Dict[str, Set[str]] = {}
    for did, doc in docs.items():
        toks = _tokens(getattr(doc, "filename", "") or "")
        party_tokens[did] = set()
        for p in parties.get(did, ()) or ():
            party_tokens[did] |= _tokens(p)
        doc_tokens[did] = toks | party_tokens[did]

    n = len(docs)
    df: Dict[str, int] = {}
    for toks in doc_tokens.values():
        for t in toks:
            df[t] = df.get(t, 0) + 1

    q_norm = _norm(query)
    q_toks = _tokens(query)
    wants_amendment = bool(re.search(r"\bamend", q_norm))
    wants_original = bool(re.search(r"\b(original|underlying|parent|base)\b", q_norm))

    scored: List[Tuple[str, float]] = []
    for did, doc in docs.items():
        if did.lower() in query.lower():
            scored.append((did, 100.0))
            continue
        overlap = q_toks & doc_tokens[did]
        # A party named in the question identifies the contract more reliably than a
        # word from the file name (files are often named loosely), so it counts for more.
        score = sum(math.log(1 + n / df[t]) * (PARTY_WEIGHT if t in party_tokens[did] else 1.0) for t in overlap)
        if score > 0:
            fname = (getattr(doc, "filename", "") or "").lower()
            for q_pat, f_pat in _TYPE_CUES:
                if re.search(q_pat, q_norm) and re.search(f_pat, fname):
                    score += 1.0
            if _is_amendment(fname):
                score += 1.5 if wants_amendment and not wants_original else -1.0
            elif wants_original:
                score += 0.5
        scored.append((did, round(score, 4)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def resolve_document(query: str, catalog: Any, margin: float = 0.5) -> Optional[str]:
    """Best single document if it clearly beats the runner-up, else None."""
    docs = getattr(catalog, "documents", {}) or {}
    ranked = rank_documents(query, catalog)
    if not ranked:
        return None
    if len(docs) == 1:
        return ranked[0][0]
    best_id, best = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    if best > 0 and best - second >= margin:
        return best_id
    return None


def plausible_documents(query: str, catalog: Any, rel: float = 0.6, max_docs: int = 4) -> List[str]:
    """Small set of contracts a question could be about when no single one is clear.

    Used to narrow retrieval for questions such as "the Access-E*TRADE Amendment and the
    original Agreement" (two related documents) or "Access's books and records" (several
    contracts with the same party). Returns [] unless the name evidence is distinctive
    and the candidate set is small, so an incidental word never narrows the search.
    """
    docs = getattr(catalog, "documents", {}) or {}
    ranked = [r for r in rank_documents(query, catalog) if r[1] > 0]
    if not ranked or len(docs) <= 1:
        return []
    top = ranked[0][1]
    # Weakest acceptable evidence: one name token shared by at most three contracts.
    if top < math.log(1 + len(docs) / 3.0) - 1e-3:
        return []
    candidates = [did for did, s in ranked if s >= top * rel]
    return candidates if len(candidates) <= max_docs else []


def resolve_documents(query: str, catalog: Any, rel: float = 0.6) -> List[str]:
    """Documents plausibly referenced (for cross-contract questions naming several)."""
    ranked = [r for r in rank_documents(query, catalog) if r[1] > 0]
    if not ranked:
        return []
    top = ranked[0][1]
    return [did for did, s in ranked if s >= top * rel][:4]
