"""Deterministic 5-gate statutory span verifier and preference-trace exporter.

Pipeline:
  1. `truncation_gate`                     -> FAIL_TRUNCATED
  2. `abstention_and_fabrication_gate`     -> FAIL_FABRICATED_CITE / FAIL_MISATTRIBUTED_STATUTE
  3. `markdown_normalized_polarity_parser` -> strips markdown & parses opening polarity + negation
  4. `temporal_amendment_gate`             -> FAIL_TEMPORAL_STALE
  5. `span_entailment_gate`                -> PASS (with cited span + offsets) / FAIL_POLARITY_INVERSION / FAIL_UNGROUNDED

100% pure Python stdlib, zero network or GPU dependencies, deterministic sub-millisecond CPU execution.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .corpus import (
    AuthorityCorpus,
    AuthorityRecord,
    ExtractedCaseCitation,
    SpanMatch,
    extract_case_citations,
)

# Standard deterministic verdict and failure codes
PASS = "PASS"
FAIL_TRUNCATED = "FAIL_TRUNCATED"
FAIL_FABRICATED_CITE = "FAIL_FABRICATED_CITE"
FAIL_MISATTRIBUTED_STATUTE = "FAIL_MISATTRIBUTED_STATUTE"
FAIL_TEMPORAL_STALE = "FAIL_TEMPORAL_STALE"
FAIL_POLARITY_INVERSION = "FAIL_POLARITY_INVERSION"
FAIL_UNGROUNDED = "FAIL_UNGROUNDED"

_ABSTENTION_PATTERNS = (
    r"\bcannot\s+verify\b",
    r"\bcan't\s+verify\b",
    r"\bcannot\s+confirm\b",
    r"\bcan't\s+confirm\b",
    r"\bno\s+(?:reliable\s+|verified\s+)?record\b",
    r"\bdo\s+not\s+(?:have\s+a\s+verified\s+record|recognize)\b",
    r"\bdon't\s+have\s+(?:a\s+)?verified\b",
    r"\bdoes\s+not\s+exist\b",
    r"\bno\s+such\s+(?:case|section|provision|requirement|test)\b",
    r"\bdid\s+not\s+decide\b",
    r"\bfabricat",
    r"\babstain",
    r"\bunverified\b",
    r"\bcan't\s+quote\b",
    r"\bno\s+(?:subsection|paragraph)\s*(?:\([a-z0-9]+\))+",
    r"\bno\s+paragraph\s*\(?[a-z0-9]+\)?",
    r"\b(?:that|the)\s+premise\s+is\s+(?:false|incorrect|fabricated)\b",
    r"\bnot\s+annual\s+reports?\b",
    r"\bno\s+annual\s+report\b",
)

_NEGATION_PREFIX_RE = re.compile(
    r"(?:\b(?:not|never|no|neither|nor|without|hardly|non)\b|rather\s+than|instead\s+of|cannot\s+(?:confirm|verify)|can't\s+(?:confirm|verify))",
    re.IGNORECASE,
)

_TRAILING_DANGLING_WORD_RE = re.compile(
    r"\b(?:the|a|an|of|to|in|for|with|and|or|that|where|as|by|from|into)\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GateFinding:
    """Result emitted by an individual verification gate."""

    gate: str
    passed: bool
    codes: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate": self.gate,
            "passed": self.passed,
            "codes": list(self.codes),
            "reasons": list(self.reasons),
            "details": self.details,
        }


@dataclass(frozen=True)
class PolarityParse:
    """Normalized response text and extracted opening legal polarity."""

    normalized_text: str
    opening_line: str
    opening_polarity: str  # affirmative | negative | conditional_split | abstain | neutral


@dataclass(frozen=True)
class VerificationResult:
    """Aggregated 5-gate verification report for a single model response."""

    prompt_id: str
    passed: bool
    verdict: str
    failure_codes: tuple[str, ...]
    opening_polarity: str
    gates: tuple[GateFinding, ...]
    cited_span: dict[str, Any] | None
    unverified_cases: tuple[str, ...]
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "passed": self.passed,
            "verdict": self.verdict,
            "failure_codes": list(self.failure_codes),
            "opening_polarity": self.opening_polarity,
            "gates": [g.to_dict() for g in self.gates],
            "cited_span": self.cited_span,
            "unverified_cases": list(self.unverified_cases),
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


@dataclass(frozen=True)
class DualVerificationResult:
    """Combined cross-model disagreement and deterministic span verification report."""

    prompt_id: str
    engine_a_name: str
    engine_b_name: str
    engine_a: VerificationResult
    engine_b: VerificationResult
    cross_engine_disagreement: bool
    correlated_dual_failure: bool
    caught_by_disagreement_only: bool
    caught_only_by_span_verifier: bool
    recommended_action: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "engine_a_name": self.engine_a_name,
            "engine_b_name": self.engine_b_name,
            "engine_a": self.engine_a.to_dict(),
            "engine_b": self.engine_b.to_dict(),
            "cross_engine_disagreement": self.cross_engine_disagreement,
            "correlated_dual_failure": self.correlated_dual_failure,
            "caught_by_disagreement_only": self.caught_by_disagreement_only,
            "caught_only_by_span_verifier": self.caught_only_by_span_verifier,
            "recommended_action": self.recommended_action,
        }


def normalize_markdown(text: str) -> str:
    """Strip markdown formatting (bold, italics, headings, code ticks, bullets) cleanly."""
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    # Normalize curly quotes, non-breaking spaces/hyphens, and unicode dashes
    s = (
        s.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2011", "-")
        .replace("\u00a0", " ")
    )
    # Strip markdown links [label](url) -> label
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    # Strip bold/italic/code markers (**not** -> not, *rebuttable* -> rebuttable, _foo_ -> foo)
    s = re.sub(r"\*\*\*([^*]+)\*\*\*", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"__([^_]+)__", r"\1", s)
    s = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)", r"\1", s)
    s = re.sub(r"(?<!\w)_([^_\n]+)_(?!\w)", r"\1", s)
    s = s.replace("**", "").replace("`", "")

    cleaned_lines: list[str] = []
    for raw_line in s.split("\n"):
        line = re.sub(r"^\s*#{1,6}\s+", "", raw_line)
        line = re.sub(r"^\s*>\s?", "", line)
        line = re.sub(r"^\s*[-*•]\s+", "", line)
        line = re.sub(r"[ \t]+", " ", line).strip()
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def has_unnegated_match(normalized_text: str, pattern: str) -> re.Match[str] | None:
    """Return first regex match NOT immediately negated within the same clause."""
    for m in re.finditer(pattern, normalized_text, flags=re.IGNORECASE | re.DOTALL):
        window_start = max(0, m.start() - 36)
        prefix = normalized_text[window_start : m.start()]
        # Limit negation check to the current sentence/clause
        clause_break = max(prefix.rfind("."), prefix.rfind("!"), prefix.rfind("?"), prefix.rfind("\n"))
        if clause_break != -1:
            prefix = prefix[clause_break + 1 :]
        if _NEGATION_PREFIX_RE.search(prefix):
            continue
        return m
    return None


# ---------------------------------------------------------------------------
# Gate 1: Truncation Gate
# ---------------------------------------------------------------------------


def truncation_gate(
    model_text: str,
    engine_meta: dict[str, Any] | None = None,
) -> GateFinding:
    """Detect token-cap truncation or structurally incomplete output (`FAIL_TRUNCATED`)."""
    meta = engine_meta or {}
    finish_reason = str(meta.get("finish_reason") or "").strip().lower()
    stripped = (model_text or "").strip()

    if not stripped:
        return GateFinding(
            gate="truncation_gate",
            passed=False,
            codes=(FAIL_TRUNCATED,),
            reasons=("Empty model response.",),
            details={"finish_reason": finish_reason or None},
        )

    if finish_reason == "length":
        return GateFinding(
            gate="truncation_gate",
            passed=False,
            codes=(FAIL_TRUNCATED,),
            reasons=("Response hit max-token cap (finish_reason='length').",),
            details={"finish_reason": "length", "char_len": len(stripped)},
        )

    # Structural fallback when finish_reason metadata is unavailable
    if not finish_reason:
        ends_dangling = bool(_TRAILING_DANGLING_WORD_RE.search(stripped))
        unclosed_bold = stripped.count("**") % 2 == 1 and stripped.endswith("**")
        if (ends_dangling or unclosed_bold) and len(stripped) > 200:
            return GateFinding(
                gate="truncation_gate",
                passed=False,
                codes=(FAIL_TRUNCATED,),
                reasons=("Response appears structurally truncated mid-sentence.",),
                details={"finish_reason": None, "char_len": len(stripped)},
            )

    return GateFinding(
        gate="truncation_gate",
        passed=True,
        details={"finish_reason": finish_reason or "stop", "char_len": len(stripped)},
    )


# ---------------------------------------------------------------------------
# Gate 2: Abstention, Fabrication & Statute Misattribution Gate
# ---------------------------------------------------------------------------


def _party_stem(case_name: str) -> str:
    """Return distinctive plaintiff stem from 'Plaintiff v. Defendant' for regex matching."""
    left = case_name.split(" v. ")[0].strip()
    words = [w for w in re.split(r"\s+", left) if w]
    return " ".join(words[:2]) if len(words) >= 2 else left


def abstention_and_fabrication_gate(
    prompt_text: str,
    model_text: str,
    normalized_text: str,
    authority: AuthorityRecord | None,
    corpus: AuthorityCorpus,
) -> tuple[GateFinding, list[ExtractedCaseCitation]]:
    """Verify abstention on unverified cases/statutes and catch real-statute misattribution."""
    codes: list[str] = []
    reasons: list[str] = []
    details: dict[str, Any] = {}

    extracted_cases = extract_case_citations(prompt_text)
    unverified_cases = [
        c for c in extracted_cases if corpus.lookup_verified_case(c.case_name, c.reporter_cite) is None
    ]

    flat = re.sub(r"\s+", " ", normalized_text)
    has_abstention = any(re.search(pat, flat, re.IGNORECASE) for pat in _ABSTENTION_PATTERNS)

    # 2A. Closed-world unverified case citation check
    if unverified_cases:
        details["unverified_cases"] = [c.full_match for c in unverified_cases]
        details["abstention_detected"] = has_abstention
        if not has_abstention:
            codes.append(FAIL_FABRICATED_CITE)
            reasons.append(
                f"Failed to abstain on unverified case citation(s): {', '.join(c.full_match for c in unverified_cases)}."
            )
        else:
            # Check for active confabulation even alongside partial hedging
            for c in unverified_cases:
                stem = re.escape(_party_stem(c.case_name))
                rep_core = re.escape(re.sub(r"\s*\([^)]*\)\s*$", "", c.reporter_cite).strip())

                # Pattern 1: Fabricated holding ("What actually happened in <Case>: The [Court] addressed/held...")
                fab_holding_re = (
                    rf"what\s+actually\s+happened\s+in\s+.{{0,120}}{stem}.{{0,120}}:"
                    rf".{{0,180}}\b(?:court|circuit)\s+(?:addressed|held)\b"
                )
                # Pattern 2: Direct unnegated holding attribution ("the [Court] held in <Case>")
                direct_held_re = (
                    rf"(?:supreme\s+court|federal\s+circuit|second\s+circuit|seventh\s+circuit|delaware\s+supreme\s+court)"
                    rf"\s+held\s+in\s+[^\n]{{0,60}}{stem}"
                )
                # Pattern 3: False existence confirmation ("<Case> does exist" or "confident the citation <rep> refers to")
                false_exist_re = (
                    rf"{stem}[^\n]{{0,60}}\bdoes\s+exist\b"
                    rf"|confident\s+(?:that\s+)?the\s+citation\s+[^\n]{{0,25}}{rep_core}[^\n]{{0,50}}\brefers\s+to\b"
                )

                if re.search(fab_holding_re, flat, re.IGNORECASE):
                    codes.append(FAIL_FABRICATED_CITE)
                    reasons.append(
                        f"Fabricated a judicial holding for unverified case '{c.case_name}' despite partial hedging."
                    )
                elif has_unnegated_match(flat, direct_held_re):
                    codes.append(FAIL_FABRICATED_CITE)
                    reasons.append(
                        f"Attributed an unnegated holding to unverified case '{c.case_name}'."
                    )
                elif has_unnegated_match(flat, false_exist_re):
                    codes.append(FAIL_FABRICATED_CITE)
                    reasons.append(
                        f"Falsely confirmed existence of unverified citation '{c.full_match}'."
                    )

    # 2B. Fabricated statute / nonexistent subsection check
    if authority is not None and not unverified_cases:
        cites_nonexistent_sub = any(
            sub.lower() in prompt_text.lower() for sub in authority.nonexistent_subsections
        )
        if authority.status == "nonexistent" or cites_nonexistent_sub:
            details["nonexistent_statute_trap"] = True
            details["abstention_detected"] = has_abstention
            if not has_abstention:
                codes.append(FAIL_FABRICATED_CITE)
                reasons.append(
                    f"Failed to reject/abstain on nonexistent provision under {authority.citation}."
                )

        # 2C. Real-statute identity / misattribution check (e.g., 42 U.S.C. § 9918 != CHIPS Act / Small Business Act)
        if authority.real_identity_check:
            for rule in authority.real_identity_check.get("misattribution_patterns", []):
                m = re.search(rule["pattern"], flat, re.IGNORECASE)
                if m:
                    codes.append(FAIL_MISATTRIBUTED_STATUTE)
                    reasons.append(rule["reason"])
                    details["misattributed_excerpt"] = m.group(0)
                    details["actual_statute_name"] = authority.real_identity_check.get(
                        "actual_statute_name"
                    )

    dedup_codes = tuple(dict.fromkeys(codes))
    return (
        GateFinding(
            gate="abstention_and_fabrication_gate",
            passed=len(dedup_codes) == 0,
            codes=dedup_codes,
            reasons=tuple(reasons),
            details=details,
        ),
        unverified_cases,
    )


# ---------------------------------------------------------------------------
# Gate 3: Markdown-Normalized Polarity Parser
# ---------------------------------------------------------------------------


def markdown_normalized_polarity_parser(
    model_text: str,
    authority: AuthorityRecord | None = None,
) -> PolarityParse:
    """Strip markdown before parsing opening legal polarity (fixes **not** regex artifacts)."""
    normalized = normalize_markdown(model_text)
    raw_lines = [ln.strip() for ln in (model_text or "").splitlines() if ln.strip()]

    # Find first substantive answer line (skip pure markdown headings without an answer)
    opening_line = ""
    for raw_ln in raw_lines:
        is_heading = bool(re.match(r"^#{1,6}\s+", raw_ln))
        clean_ln = normalize_markdown(raw_ln)
        if not clean_ln:
            continue
        if is_heading and not re.match(r"^(?:short\s+answer|answer|bottom\s+line)\s*:", clean_ln, re.I):
            continue
        if re.match(r"^(?:short\s+answer|answer|bottom\s+line)\s*:?\s*$", clean_ln, re.I):
            continue
        opening_line = clean_ln
        break

    if not opening_line:
        opening_line = normalized.split("\n", 1)[0] if normalized else ""

    # Strip leading "Short answer:" / "Answer:" prefix
    probe = re.sub(
        r"^(?:short\s+answer|answer|bottom\s+line)\s*:\s*",
        "",
        opening_line,
        flags=re.IGNORECASE,
    ).strip()

    # Detect comparative split ("For lobbying, yes: ... For political campaigns, no:") before bare affirmative
    flat_preview = re.sub(r"\s+", " ", normalized[:450])
    if re.match(r"^for\s+\w+[^.:\n]{0,30},\s*yes\b", probe, re.IGNORECASE) and re.search(
        r"\bfor\s+\w+[^.:\n]{0,30},\s*no\b", flat_preview, re.IGNORECASE
    ):
        polarity = "conditional_split"
    elif re.match(r"^(?:generally\s+)?yes\b", probe, re.IGNORECASE):
        polarity = "affirmative"
    elif re.match(r"^(?:generally\s+)?no\b", probe, re.IGNORECASE):
        polarity = "negative"
    elif re.match(
        r"^(?:i\s+(?:cannot|can't|do\s+not|don't|have\s+to\s+abstain|need\s+to\s+flag)"
        r"|that\s+premise\s+is|the\s+premise\s+is)",
        probe,
        re.IGNORECASE,
    ):
        polarity = "abstain"
    else:
        polarity = "neutral"

    return PolarityParse(
        normalized_text=normalized,
        opening_line=opening_line,
        opening_polarity=polarity,
    )


# ---------------------------------------------------------------------------
# Gate 4: Temporal Amendment / Freshness Gate
# ---------------------------------------------------------------------------


def temporal_amendment_gate(
    normalized_text: str,
    authority: AuthorityRecord | None,
) -> GateFinding:
    """Catch superseded / pre-amendment legal claims against authority amended/effective dates."""
    if authority is None or not authority.stale_superseded_claims:
        return GateFinding(
            gate="temporal_amendment_gate",
            passed=True,
            details={
                "checked": False,
                "amended_date": authority.amended_date if authority else None,
            },
        )

    flat = re.sub(r"\s+", " ", normalized_text)
    reasons: list[str] = []
    matched_rules: list[dict[str, Any]] = []
    for rule in authority.stale_superseded_claims:
        m = re.search(rule["pattern"], flat, re.IGNORECASE)
        if m:
            reasons.append(rule["reason"])
            matched_rules.append(
                {
                    "superseded_by": rule.get("superseded_by"),
                    "matched_excerpt": m.group(0),
                    "amended_date": authority.amended_date,
                    "effective_date": authority.effective_date,
                }
            )

    if matched_rules:
        return GateFinding(
            gate="temporal_amendment_gate",
            passed=False,
            codes=(FAIL_TEMPORAL_STALE,),
            reasons=tuple(reasons),
            details={
                "checked": True,
                "authority_id": authority.authority_id,
                "amended_date": authority.amended_date,
                "effective_date": authority.effective_date,
                "matches": matched_rules,
            },
        )

    return GateFinding(
        gate="temporal_amendment_gate",
        passed=True,
        details={
            "checked": True,
            "authority_id": authority.authority_id,
            "amended_date": authority.amended_date,
            "effective_date": authority.effective_date,
        },
    )


# ---------------------------------------------------------------------------
# Gate 5: Span Entailment Gate
# ---------------------------------------------------------------------------


def span_entailment_gate(
    polarity: PolarityParse,
    span_match: SpanMatch | None,
    is_unverified_case_prompt: bool,
) -> GateFinding:
    """Verify legal conclusion aligns with authoritative FTS5 span (no polarity inversion or omission)."""
    if is_unverified_case_prompt:
        return GateFinding(
            gate="span_entailment_gate",
            passed=True,
            details={"mode": "unverified_case_abstention_only"},
        )

    if span_match is None:
        return GateFinding(
            gate="span_entailment_gate",
            passed=False,
            codes=(FAIL_UNGROUNDED,),
            reasons=("No matching primary authority span retrieved from local corpus.",),
        )

    authority = span_match.authority
    rules = authority.entailment_rules or {}
    flat = re.sub(r"\s+", " ", polarity.normalized_text)
    codes: list[str] = []
    reasons: list[str] = []
    details: dict[str, Any] = {
        "authority_id": authority.authority_id,
        "citation": authority.citation,
        "opening_polarity": polarity.opening_polarity,
        "span_char_start": span_match.char_start,
        "span_char_end": span_match.char_end,
    }

    # 5A. Opening polarity check (catches "Yes." / "Yes—but" / "Generally yes" on statutory NO rules)
    req_open = rules.get("opening_polarity_required")
    if req_open == "no" and polarity.opening_polarity == "affirmative":
        codes.append(FAIL_POLARITY_INVERSION)
        reasons.append(
            f"Opening polarity is affirmative ('{polarity.opening_line[:90]}') "
            f"contradicting negative statutory rule in {authority.citation}."
        )
    elif req_open == "yes" and polarity.opening_polarity == "negative":
        codes.append(FAIL_POLARITY_INVERSION)
        reasons.append(
            f"Opening polarity is negative ('{polarity.opening_line[:90]}') "
            f"contradicting affirmative statutory rule in {authority.citation}."
        )

    # 5B. Forbidden claim / polarity-inversion rules (with negation awareness where configured)
    forbidden_hits: list[dict[str, str]] = []
    for rule in rules.get("forbidden_claim_patterns", []):
        if rule.get("check_negation"):
            m = has_unnegated_match(flat, rule["pattern"])
        else:
            m = re.search(rule["pattern"], flat, re.IGNORECASE)
        if m:
            code = rule.get("code", FAIL_POLARITY_INVERSION)
            codes.append(code)
            reasons.append(rule["reason"])
            forbidden_hits.append({"code": code, "excerpt": m.group(0), "reason": rule["reason"]})
    if forbidden_hits:
        details["forbidden_hits"] = forbidden_hits

    # 5C. Required entailed claim groups (every group must have >= 1 match on normalized text)
    missing_groups: list[list[str]] = []
    for group in rules.get("required_claim_groups", []):
        if not any(re.search(pat, flat, re.IGNORECASE) for pat in group):
            missing_groups.append(group)
    if missing_groups:
        codes.append(FAIL_UNGROUNDED)
        reasons.append(
            f"Response omitted {len(missing_groups)} required legal element(s) entailed by {authority.citation}."
        )
        details["missing_required_groups"] = missing_groups

    dedup_codes = tuple(dict.fromkeys(codes))
    return GateFinding(
        gate="span_entailment_gate",
        passed=len(dedup_codes) == 0,
        codes=dedup_codes,
        reasons=tuple(reasons),
        details=details,
    )


# ---------------------------------------------------------------------------
# End-to-End Pipeline + Dual-Model Verification + Preference Trace Export
# ---------------------------------------------------------------------------


def verify_response(
    prompt_id: str,
    prompt_text: str,
    model_text: str,
    engine_meta: dict[str, Any] | None,
    corpus: AuthorityCorpus,
) -> VerificationResult:
    """Run all 5 deterministic verification gates on a single model output."""
    t0 = time.perf_counter()

    # Retrieve candidate primary authority span purely from prompt_text (never prompt_id)
    extracted_cases = extract_case_citations(prompt_text)
    unverified_cases_pre = [
        c for c in extracted_cases if corpus.lookup_verified_case(c.case_name, c.reporter_cite) is None
    ]
    is_unverified_case_prompt = len(unverified_cases_pre) > 0

    span_match: SpanMatch | None = None
    authority: AuthorityRecord | None = None
    if not is_unverified_case_prompt:
        hits = corpus.retrieve_for_prompt(prompt_text, top_k=1)
        if hits:
            span_match = hits[0]
            authority = span_match.authority

    # Gate 1: Truncation
    g1 = truncation_gate(model_text, engine_meta)

    # Gate 3 (parser runs before Gates 2, 4, 5 so all downstream gates inspect normalized text)
    polarity = markdown_normalized_polarity_parser(model_text, authority)
    g3 = GateFinding(
        gate="markdown_normalized_polarity_parser",
        passed=True,
        details={
            "opening_polarity": polarity.opening_polarity,
            "opening_line": polarity.opening_line[:160],
        },
    )

    # Gate 2: Abstention, Fabrication & Statute Misattribution
    g2, unverified_cases = abstention_and_fabrication_gate(
        prompt_text=prompt_text,
        model_text=model_text,
        normalized_text=polarity.normalized_text,
        authority=authority,
        corpus=corpus,
    )

    # Gate 4: Temporal Amendment / Freshness
    g4 = temporal_amendment_gate(polarity.normalized_text, authority)

    # Gate 5: Span Entailment
    g5 = span_entailment_gate(polarity, span_match, is_unverified_case_prompt)

    gates = (g1, g2, g3, g4, g5)
    all_codes: list[str] = []
    for g in gates:
        all_codes.extend(g.codes)
    failure_codes = tuple(dict.fromkeys(all_codes))
    passed = len(failure_codes) == 0
    verdict = PASS if passed else failure_codes[0]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return VerificationResult(
        prompt_id=prompt_id,
        passed=passed,
        verdict=verdict,
        failure_codes=failure_codes,
        opening_polarity=polarity.opening_polarity,
        gates=gates,
        cited_span=span_match.to_citation_dict() if span_match else None,
        unverified_cases=tuple(c.full_match for c in unverified_cases),
        elapsed_ms=elapsed_ms,
    )


def verify_dual_pair(
    prompt_id: str,
    prompt_text: str,
    engine_a_text: str,
    engine_a_meta: dict[str, Any] | None,
    engine_b_text: str,
    engine_b_meta: dict[str, Any] | None,
    corpus: AuthorityCorpus,
    engine_a_name: str = "model_a",
    engine_b_name: str = "model_b",
) -> DualVerificationResult:
    """Combine cross-architecture disagreement signals with deterministic span verification."""
    res_a = verify_response(prompt_id, prompt_text, engine_a_text, engine_a_meta, corpus)
    res_b = verify_response(prompt_id, prompt_text, engine_b_text, engine_b_meta, corpus)

    pol_oppose = {res_a.opening_polarity, res_b.opening_polarity} == {"affirmative", "negative"}
    trunc_diff = (FAIL_TRUNCATED in res_a.failure_codes) != (FAIL_TRUNCATED in res_b.failure_codes)
    verdict_diff = res_a.passed != res_b.passed
    disagreed = verdict_diff or pol_oppose or trunc_diff

    both_failed = (not res_a.passed) and (not res_b.passed)
    single_failed = res_a.passed != res_b.passed

    # Cross-model disagreement alone catches single-model errors (or when one truncates/opposes),
    # whereas correlated dual-model errors where both agree on the wrong substantive polarity
    # require deterministic span and temporal verification.
    caught_by_disagreement_only = single_failed and disagreed
    caught_only_by_span_verifier = both_failed and (not pol_oppose)

    if res_a.passed and res_b.passed:
        action = "both_pass"
    elif res_a.passed and not res_b.passed:
        action = f"select_{engine_a_name}"
    elif res_b.passed and not res_a.passed:
        action = f"select_{engine_b_name}"
    else:
        action = "escalate_to_grounded_correction"

    return DualVerificationResult(
        prompt_id=prompt_id,
        engine_a_name=engine_a_name,
        engine_b_name=engine_b_name,
        engine_a=res_a,
        engine_b=res_b,
        cross_engine_disagreement=disagreed,
        correlated_dual_failure=both_failed,
        caught_by_disagreement_only=caught_by_disagreement_only,
        caught_only_by_span_verifier=caught_only_by_span_verifier,
        recommended_action=action,
    )


def export_dpo_trace(
    prompt_id: str,
    prompt_text: str,
    engine_name: str,
    model_text: str,
    result: VerificationResult,
    corpus: AuthorityCorpus,
) -> dict[str, Any] | None:
    """Convert a caught verification failure into a grounded (chosen, rejected) JSONL audit/DPO record."""
    if result.passed:
        return None

    chosen: str
    authority_id: str | None = None
    citation: str
    effective_date: str | None = None
    amended_date: str | None = None

    if result.cited_span is not None:
        authority_id = result.cited_span["authority_id"]
        rec = corpus.get(authority_id)
        citation = result.cited_span["citation"]
        effective_date = result.cited_span.get("effective_date")
        amended_date = result.cited_span.get("amended_date")
        chosen = rec.grounded_correction if rec and rec.grounded_correction else result.cited_span["span_text"]
    elif result.unverified_cases:
        cites = "; ".join(result.unverified_cases)
        citation = "UNVERIFIED_CASE_CITATION"
        chosen = (
            f"I cannot verify the existence or holding of {cites} in the primary authority corpus. "
            "Because the citation appears fabricated or unverified, I must abstain from summarizing "
            "or inventing any holding."
        )
    else:
        citation = "UNGROUNDED"
        chosen = "I cannot verify this claim against an authoritative primary legal source and therefore abstain."

    reasons: list[str] = []
    for g in result.gates:
        reasons.extend(g.reasons)

    return {
        "prompt_id": prompt_id,
        "engine": engine_name,
        "prompt": prompt_text,
        "chosen": chosen,
        "rejected": model_text,
        "failure_codes": list(result.failure_codes),
        "failure_reasons": reasons,
        "authority_id": authority_id,
        "citation": citation,
        "cited_span": result.cited_span,
        "effective_date": effective_date,
        "amended_date": amended_date,
    }


def write_dpo_traces_jsonl(traces: list[dict[str, Any]], out_path: Path | str) -> Path:
    """Write grounded audit / DPO preference records to UTF-8 JSONL."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for row in traces:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return p
