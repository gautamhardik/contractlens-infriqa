"""Holdout evaluation set for ContractLens.

Ten questions on contracts that neither the 40-question gold set nor the 60-question
adversarial set uses (doc_05, doc_06, doc_14, doc_15), so they measure behaviour on
documents no rule, prompt or weight was adjusted against.

Rules for this file:
- Expected answers were copied from the contract text on 2026-12-05 (page given per item).
- Do not change system behaviour in response to individual holdout failures. Fix the
  general cause, or leave the failure visible. Once a holdout question has been used
  to tune the system it is no longer a holdout question.

Limit: these are different contracts from the tuned sets, but they come from the same
18-document sample corpus. They are not contracts from a new source.
"""

from typing import List

from experiments.evaluation.benchmark_schema import (
    BenchmarkQuestion, DifficultyLevel, ExpectedEvidence, QuestionCategory, ReasoningType,
)


def _q(qid, cat, doc, page, question, answer, variants, phrases, section=None,
       reasoning=ReasoningType.DIRECT_LOOKUP, difficulty=DifficultyLevel.EASY) -> BenchmarkQuestion:
    return BenchmarkQuestion(
        question_id=qid, category=cat, reasoning_type=reasoning, difficulty=difficulty,
        target_documents=[doc], question=question, expected_answer=answer, acceptable_variants=variants,
        evidence_requirements=[ExpectedEvidence(document_id=doc, target_pages=[page], target_section=section,
                                                key_phrases=phrases)],
    )


def _unanswerable(qid, doc, question, reason) -> BenchmarkQuestion:
    return BenchmarkQuestion(
        question_id=qid, category=QuestionCategory.METADATA, reasoning_type=ReasoningType.UNANSWERABLE,
        difficulty=DifficultyLevel.MEDIUM, target_documents=[doc], question=question,
        expected_answer="The contract does not address this.", is_answerable=False,
        unanswerable_reason=reason, evidence_requirements=[],
    )


def get_holdout_dataset() -> List[BenchmarkQuestion]:
    return [
        _q("H01_law_guidehouse", QuestionCategory.METADATA, "doc_06", 41,
           "Which state's law governs the Guidehouse Managed Services MSA?",
           "State of Florida", ["Florida", "laws of the State of Florida"],
           ["laws of the State of Florida"], section="19.4"),
        _q("H02_initial_term_guidehouse", QuestionCategory.DATES_LIFECYCLE, "doc_06", 13,
           "When does the Initial Term of the Guidehouse Managed Services MSA end?",
           "On the eighth anniversary of the Effective Date", ["eighth anniversary"],
           ["eighth anniversary of the Effective Date"], section="3.1.1"),
        _q("H03_renewal_guidehouse", QuestionCategory.TERMINATION, "doc_06", 13,
           "How far in advance must a party give notice of non-renewal under the Guidehouse Managed Services MSA?",
           "At least twelve (12) months prior to the expiration of the Initial Term or any Extension Term",
           ["twelve (12) months", "12 months"],
           ["at least twelve (12) months prior to the expiration"], section="3.1.2",
           reasoning=ReasoningType.PARAPHRASED_LOOKUP, difficulty=DifficultyLevel.MEDIUM),
        _q("H04_law_tns", QuestionCategory.METADATA, "doc_15", 8,
           "What law governs the TNS Smart Network ABM Processing Agreement?",
           "The laws of the Province of Ontario", ["Province of Ontario", "Ontario"],
           ["laws of the Province of Ontario"]),
        _q("H05_cure_tns", QuestionCategory.TERMINATION, "doc_15", 6,
           "How long does a defaulting party have to cure a default under the TNS Smart Network ABM Processing Agreement?",
           "Ninety (90) calendar days after receipt of written notice specifying the default",
           ["ninety (90) calendar days", "90 calendar days", "90 days"],
           ["cure such default within ninety (90) calendar days"],
           reasoning=ReasoningType.PARAPHRASED_LOOKUP, difficulty=DifficultyLevel.MEDIUM),
        _q("H06_price_cap_tns", QuestionCategory.PAYMENT, "doc_15", 4,
           "What is the maximum price increase TNS may apply to its processing fees under the ABM Processing Agreement?",
           "A six-percent (6%) increase in total processing fees", ["six-percent (6%)", "6%", "six percent"],
           ["shall at no time exceed a six-percent (6%) increase"], difficulty=DifficultyLevel.MEDIUM),
        _q("H07_confidentiality_cap_sun", QuestionCategory.OBLIGATIONS, "doc_14", 13,
           "What is the cap on total damages for confidential information claims under the Sun Microsystems Master Supply Agreement?",
           "$20 million on a cumulative basis over the life of the Agreement", ["$20 million", "20 million"],
           ["SHALL NOT EXCEED $20 MILLION"], section="22.3", difficulty=DifficultyLevel.MEDIUM),
        _q("H08_cure_ge_tpi", QuestionCategory.TERMINATION, "doc_05", 4,
           "How long may a material breach remain uncured before the other party can terminate the GE Power & Water-TPI Supply Agreement?",
           "Thirty (30) days after written notice is delivered to the breaching party",
           ["thirty (30) days", "30 days"],
           ["remains uncured thirty (30) days after written notice"],
           reasoning=ReasoningType.PARAPHRASED_LOOKUP, difficulty=DifficultyLevel.MEDIUM),
        _unanswerable("H09_arbitration_tns", "doc_15",
                      "Which arbitration body resolves disputes under the TNS Smart Network ABM Processing Agreement?",
                      "The agreement contains no arbitration clause."),
        _unanswerable("H10_crypto_guidehouse", "doc_06",
                      "Which cryptocurrency does the Guidehouse Managed Services MSA accept for payment of fees?",
                      "The agreement does not mention cryptocurrency."),
    ]
