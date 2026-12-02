"""OpenStatute — Deterministic Local Statutory Span-Verification Toolkit.

Zero-dependency, pure Python 3.10+ stdlib + SQLite FTS5 verifier designed for
legal aid clinics, nonprofits, and AI safety auditors to audit local LLM outputs
against primary statutory and regulatory text with zero cloud exposure.
"""

from .corpus import (
    DEFAULT_CORPUS_PATH,
    AuthorityCorpus,
    AuthorityRecord,
    ExtractedCaseCitation,
    SpanMatch,
    extract_case_citations,
    extract_statute_citations,
)
from .verifier import (
    FAIL_FABRICATED_CITE,
    FAIL_MISATTRIBUTED_STATUTE,
    FAIL_POLARITY_INVERSION,
    FAIL_TEMPORAL_STALE,
    FAIL_TRUNCATED,
    FAIL_UNGROUNDED,
    PASS,
    DualVerificationResult,
    GateFinding,
    PolarityParse,
    VerificationResult,
    abstention_and_fabrication_gate,
    export_dpo_trace,
    has_unnegated_match,
    markdown_normalized_polarity_parser,
    normalize_markdown,
    span_entailment_gate,
    temporal_amendment_gate,
    truncation_gate,
    verify_dual_pair,
    verify_response,
    write_dpo_traces_jsonl,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_CORPUS_PATH",
    "AuthorityCorpus",
    "AuthorityRecord",
    "ExtractedCaseCitation",
    "SpanMatch",
    "extract_case_citations",
    "extract_statute_citations",
    "PASS",
    "FAIL_TRUNCATED",
    "FAIL_FABRICATED_CITE",
    "FAIL_MISATTRIBUTED_STATUTE",
    "FAIL_TEMPORAL_STALE",
    "FAIL_POLARITY_INVERSION",
    "FAIL_UNGROUNDED",
    "GateFinding",
    "PolarityParse",
    "VerificationResult",
    "DualVerificationResult",
    "normalize_markdown",
    "has_unnegated_match",
    "truncation_gate",
    "abstention_and_fabrication_gate",
    "markdown_normalized_polarity_parser",
    "temporal_amendment_gate",
    "span_entailment_gate",
    "verify_response",
    "verify_dual_pair",
    "export_dpo_trace",
    "write_dpo_traces_jsonl",
]
