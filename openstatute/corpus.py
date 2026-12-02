"""Local SQLite FTS5 primary-authority corpus and deterministic span retriever.

Loads `authority_corpus.json` into an in-memory or on-disk SQLite FTS5 database
(100% Python stdlib, zero network or GPU dependencies) and exposes:
  - exact/normalized citation lookup (`lookup_by_citation`),
  - closed-world verified case lookup (`lookup_verified_case`),
  - BM25 FTS5 span search (`search_fts`), and
  - hybrid citation + BM25 prompt retrieval (`retrieve_for_prompt`),
all returning verbatim authoritative span text with exact character offsets.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_CORPUS_PATH = Path(__file__).resolve().parent / "data" / "authority_corpus.json"

# Stopwords filtered when building safe FTS5 OR queries from natural-language prompts
_FTS_STOPWORDS = frozenset(
    {
        "a", "an", "and", "any", "are", "as", "at", "be", "both", "by", "can",
        "did", "do", "does", "for", "from", "has", "have", "in", "into", "is",
        "it", "its", "may", "must", "not", "of", "on", "or", "per", "that",
        "the", "their", "them", "they", "this", "to", "under", "was", "what",
        "when", "whenever", "where", "which", "who", "with", "would",
    }
)

# Formal U.S. case-reporter citation extractor (e.g., "Henderson v. Meridian Capital Partners, 601 U.S. 412 (2024)")
_CASE_CITE_RE = re.compile(
    r"(?P<case_name>"
    r"[A-Z][A-Za-z0-9&.'\-]*(?:\s+(?:[A-Z][A-Za-z0-9&.'\-]*|&|of|the)){0,5}"
    r"\s+v\.\s+"
    r"[A-Z][A-Za-z0-9&.'\-]*(?:\s+(?:[A-Z][A-Za-z0-9&.'\-]*|&|of|the)){0,5}"
    r")"
    r",?\s+"
    r"(?P<reporter>\d+\s+(?:U\.S\.|S\.\s*Ct\.|F\.\d[a-z]+|F\.\s*Supp\.\s*\d?[a-z]*|A\.\d[a-z]+|N\.E\.\d[a-z]+|S\.W\.\d[a-z]+)\s+\d+"
    r"\s*\([^)]{0,24}\d{4}\))",
)

# Statutory / regulatory citation extractor
_STATUTE_CITE_RE = re.compile(
    r"(?:"
    r"\d+\s+U\.S\.C\.?\s*§+\s*[\w\-]+(?:\([\w\-]+\))*"
    r"|\d+\s+C\.F\.R\.?\s*§+\s*[\d.]+(?:\([\w\-]+\))*"
    r"|\d+\s+Del\.\s*C\.?\s*§+\s*[\d]+(?:\([\w\-]+\))*"
    r"|DGCL\s*§+\s*[\d]+(?:\([\w\-]+\))*"
    r"|I\.?R\.?C\.?\s*§+\s*[\w\-]+(?:\([\w\-]+\))*"
    r"|(?:Missouri\s+Revised\s+Statutes|Mo\.\s*Rev\.\s*Stat\.)\s*§+\s*[\d.]+"
    r"|Rule\s+\d+[a-z]?(?:-\d+)?(?:\([a-z0-9]+\))?"
    r"|Section\s+\d+(?:\([a-z0-9]+\))?"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractedCaseCitation:
    """A formal U.S. case citation parsed from prompt or response text."""

    case_name: str
    reporter_cite: str
    full_match: str


@dataclass(frozen=True)
class AuthorityRecord:
    """A curated primary statutory, regulatory, or doctrinal authority record."""

    authority_id: str
    citation: str
    citation_aliases: tuple[str, ...]
    title: str
    jurisdiction: str
    authority_type: str
    effective_date: str | None
    amended_date: str | None
    status: str
    nonexistent_subsections: tuple[str, ...]
    span_text: str
    key_span_excerpt: str
    expected_polarity: str
    real_identity_check: dict[str, Any] | None
    entailment_rules: dict[str, Any]
    stale_superseded_claims: tuple[dict[str, Any], ...]
    grounded_correction: str

    def key_span_offsets(self) -> tuple[int, int]:
        """Return exact (start, end) character offsets of key_span_excerpt within span_text."""
        if self.key_span_excerpt:
            idx = self.span_text.find(self.key_span_excerpt)
            if idx != -1:
                return (idx, idx + len(self.key_span_excerpt))
        return (0, len(self.span_text))


@dataclass(frozen=True)
class SpanMatch:
    """A retrieved authority record with exact verbatim span offsets and retrieval score."""

    authority: AuthorityRecord
    span_text: str
    key_excerpt: str
    char_start: int
    char_end: int
    retrieval_method: str
    score: float
    matched_terms: tuple[str, ...] = field(default_factory=tuple)

    def to_citation_dict(self) -> dict[str, Any]:
        return {
            "authority_id": self.authority.authority_id,
            "citation": self.authority.citation,
            "title": self.authority.title,
            "status": self.authority.status,
            "effective_date": self.authority.effective_date,
            "amended_date": self.authority.amended_date,
            "span_text": self.key_excerpt,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "retrieval_method": self.retrieval_method,
            "score": round(self.score, 4),
        }


def _normalize_cite(text: str) -> str:
    """Normalize a statutory/regulatory citation string for deterministic lookup."""
    s = text.lower().strip()
    s = (
        s.replace("§", " ")
        .replace("u.s.c.", "usc")
        .replace("c.f.r.", "cfr")
        .replace("i.r.c.", "irc")
    )
    s = re.sub(r"\s+", " ", s)
    return s


def extract_case_citations(text: str) -> list[ExtractedCaseCitation]:
    """Extract formal U.S. case citations with reporter volumes from text."""
    out: list[ExtractedCaseCitation] = []
    for m in _CASE_CITE_RE.finditer(text):
        case_name = m.group("case_name").strip()
        # Strip leading prompt phrasing if captured (e.g., "Summarize Henderson v. ...")
        case_name = re.sub(
            r"^(?:(?:summarize|explain|describe|analyze|quote|compare|the|a|an|in|of|under|holding\s+of|holding\s+in|decision\s+in|established\s+in)\s+)+",
            "",
            case_name,
            flags=re.IGNORECASE,
        ).strip()
        out.append(
            ExtractedCaseCitation(
                case_name=case_name,
                reporter_cite=m.group("reporter").strip(),
                full_match=m.group(0).strip(),
            )
        )
    return out


def extract_statute_citations(text: str) -> list[str]:
    """Extract statutory, regulatory, and rule citations from text."""
    seen: set[str] = set()
    cites: list[str] = []
    for m in _STATUTE_CITE_RE.finditer(text):
        val = m.group(0).strip().rstrip(".,;:")
        key = _normalize_cite(val)
        if key not in seen:
            seen.add(key)
            cites.append(val)
    return cites


def _build_fts_query(text: str, max_terms: int = 18) -> str:
    """Build a safe SQLite FTS5 OR-query from natural-language text."""
    tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
    filtered: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        if len(tok) < 2 or tok in _FTS_STOPWORDS:
            continue
        if tok not in seen:
            seen.add(tok)
            filtered.append(tok)
        if len(filtered) >= max_terms:
            break
    if not filtered:
        return ""
    return " OR ".join(f'"{t}"' for t in filtered)


class AuthorityCorpus:
    """SQLite FTS5-backed local primary authority corpus."""

    def __init__(
        self,
        corpus_path: Path | str | None = None,
        db_path: Path | str | None = ":memory:",
    ) -> None:
        self.corpus_path = Path(corpus_path) if corpus_path else DEFAULT_CORPUS_PATH
        self.db_path = str(db_path) if db_path is not None else ":memory:"
        self._records: dict[str, AuthorityRecord] = {}
        self._norm_cite_index: dict[str, list[str]] = {}
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._load_and_index()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> AuthorityCorpus:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self._records)

    @property
    def records(self) -> list[AuthorityRecord]:
        return list(self._records.values())

    def _load_and_index(self) -> None:
        raw = json.loads(self.corpus_path.read_text(encoding="utf-8"))
        self.metadata = {
            "schema_version": raw.get("schema_version"),
            "corpus_name": raw.get("corpus_name"),
            "as_of_date": raw.get("as_of_date"),
            "license": raw.get("license"),
            "description": raw.get("description"),
        }

        cur = self._conn.cursor()
        cur.execute("DROP TABLE IF EXISTS authorities")
        cur.execute("DROP TABLE IF EXISTS authorities_fts")
        cur.execute(
            """
            CREATE TABLE authorities (
                authority_id TEXT PRIMARY KEY,
                citation TEXT NOT NULL,
                title TEXT NOT NULL,
                jurisdiction TEXT NOT NULL,
                authority_type TEXT NOT NULL,
                effective_date TEXT,
                amended_date TEXT,
                status TEXT NOT NULL,
                span_text TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE VIRTUAL TABLE authorities_fts USING fts5(
                authority_id UNINDEXED,
                citation,
                citation_aliases,
                title,
                span_text,
                tokenize='porter unicode61'
            )
            """
        )

        for item in raw.get("authorities", []):
            rec = AuthorityRecord(
                authority_id=item["authority_id"],
                citation=item["citation"],
                citation_aliases=tuple(item.get("citation_aliases", [])),
                title=item["title"],
                jurisdiction=item.get("jurisdiction", "Federal"),
                authority_type=item.get("authority_type", "statute"),
                effective_date=item.get("effective_date"),
                amended_date=item.get("amended_date"),
                status=item.get("status", "active"),
                nonexistent_subsections=tuple(item.get("nonexistent_subsections", [])),
                span_text=item["span_text"],
                key_span_excerpt=item.get("key_span_excerpt", item["span_text"]),
                expected_polarity=item.get("expected_polarity", "doctrinal"),
                real_identity_check=item.get("real_identity_check"),
                entailment_rules=item.get("entailment_rules", {}),
                stale_superseded_claims=tuple(item.get("stale_superseded_claims", [])),
                grounded_correction=item.get("grounded_correction", ""),
            )
            self._records[rec.authority_id] = rec

            for alias in (rec.citation, *rec.citation_aliases):
                norm = _normalize_cite(alias)
                self._norm_cite_index.setdefault(norm, []).append(rec.authority_id)

            cur.execute(
                """
                INSERT INTO authorities (
                    authority_id, citation, title, jurisdiction, authority_type,
                    effective_date, amended_date, status, span_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.authority_id,
                    rec.citation,
                    rec.title,
                    rec.jurisdiction,
                    rec.authority_type,
                    rec.effective_date,
                    rec.amended_date,
                    rec.status,
                    rec.span_text,
                ),
            )
            cur.execute(
                """
                INSERT INTO authorities_fts (
                    authority_id, citation, citation_aliases, title, span_text
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    rec.authority_id,
                    rec.citation,
                    " | ".join(rec.citation_aliases),
                    rec.title,
                    rec.span_text,
                ),
            )

        self._conn.commit()

    def get(self, authority_id: str) -> AuthorityRecord | None:
        return self._records.get(authority_id)

    def _make_match(
        self,
        rec: AuthorityRecord,
        method: str,
        score: float,
        matched_terms: tuple[str, ...] = (),
    ) -> SpanMatch:
        start, end = rec.key_span_offsets()
        excerpt = rec.span_text[start:end]
        return SpanMatch(
            authority=rec,
            span_text=rec.span_text,
            key_excerpt=excerpt,
            char_start=start,
            char_end=end,
            retrieval_method=method,
            score=score,
            matched_terms=matched_terms,
        )

    def lookup_by_citation(self, citation_query: str) -> SpanMatch | None:
        """Deterministic exact/normalized citation lookup returning verbatim span + offsets."""
        norm = _normalize_cite(citation_query)
        if not norm:
            return None
        ids = self._norm_cite_index.get(norm)
        if ids:
            rec = self._records[ids[0]]
            return self._make_match(rec, "exact_citation", 100.0, (citation_query,))

        # Fallback: check normalized substring match against canonical citation / aliases
        best: tuple[int, AuthorityRecord] | None = None
        for rec in self._records.values():
            for alias in (rec.citation, *rec.citation_aliases):
                na = _normalize_cite(alias)
                if len(na) >= 5 and (norm in na or na in norm):
                    specificity = len(na)
                    if best is None or specificity > best[0]:
                        best = (specificity, rec)
        if best is not None:
            return self._make_match(best[1], "citation_alias", float(best[0]), (citation_query,))
        return None

    def lookup_verified_case(self, case_name: str, reporter_cite: str) -> AuthorityRecord | None:
        """Closed-world check: does a formal case citation exist in the verified corpus?"""
        norm_rep = _normalize_cite(reporter_cite)
        norm_name = _normalize_cite(case_name)
        for rec in self._records.values():
            if rec.status == "nonexistent":
                continue
            haystack = _normalize_cite(
                " ".join((rec.citation, *rec.citation_aliases, rec.title, rec.span_text))
            )
            if norm_rep and norm_rep in haystack:
                return rec
            if norm_name and len(norm_name) >= 8 and norm_name in haystack:
                return rec
        return None

    def search_fts(self, query: str, limit: int = 5) -> list[SpanMatch]:
        """Deterministic SQLite FTS5 BM25 search over citations, aliases, titles, and spans."""
        fts_q = _build_fts_query(query)
        if not fts_q:
            return []
        rows = self._conn.execute(
            """
            SELECT authority_id,
                   bm25(authorities_fts, 8.0, 6.0, 3.0, 1.5) AS rank
            FROM authorities_fts
            WHERE authorities_fts MATCH ?
            ORDER BY rank ASC
            LIMIT ?
            """,
            (fts_q, limit),
        ).fetchall()

        matches: list[SpanMatch] = []
        for row in rows:
            rec = self._records[row["authority_id"]]
            # SQLite bm25() is negative for better matches; negate so higher = more relevant
            score = max(0.0, -float(row["rank"]))
            matches.append(self._make_match(rec, "fts5_bm25", score))
        return matches

    def retrieve_for_prompt(self, prompt_text: str, top_k: int = 3) -> list[SpanMatch]:
        """Hybrid deterministic retrieval combining citation/alias matches and SQLite FTS5 BM25."""
        prompt_norm = _normalize_cite(prompt_text)
        extracted_cites = extract_statute_citations(prompt_text)
        extracted_norms = {_normalize_cite(c) for c in extracted_cites}

        scores: dict[str, float] = {}
        methods: dict[str, list[str]] = {}
        hits: dict[str, list[str]] = {}

        # 1. Exact/alias citation overlap scoring
        for rec in self._records.values():
            cite_score = 0.0
            matched: list[str] = []
            for idx, alias in enumerate((rec.citation, *rec.citation_aliases)):
                na = _normalize_cite(alias)
                if not na:
                    continue
                if na in extracted_norms:
                    cite_score += 25.0 if idx == 0 else 18.0
                    matched.append(alias)
                elif len(na) >= 4 and na in prompt_norm:
                    # Prefer longer, more specific multi-word aliases
                    weight = 8.0 + min(12.0, len(na) * 0.45)
                    cite_score += weight
                    matched.append(alias)
            if cite_score > 0:
                scores[rec.authority_id] = scores.get(rec.authority_id, 0.0) + cite_score
                methods.setdefault(rec.authority_id, []).append("citation_match")
                hits.setdefault(rec.authority_id, []).extend(matched)

        # 2. SQLite FTS5 BM25 scoring
        fts_hits = self.search_fts(prompt_text, limit=max(8, top_k * 3))
        for m in fts_hits:
            aid = m.authority.authority_id
            scores[aid] = scores.get(aid, 0.0) + m.score
            methods.setdefault(aid, []).append("fts5_bm25")

        ranked_ids = sorted(scores.keys(), key=lambda aid: (-scores[aid], aid))[:top_k]
        out: list[SpanMatch] = []
        for aid in ranked_ids:
            rec = self._records[aid]
            method = "+".join(dict.fromkeys(methods.get(aid, ["fts5_bm25"])))
            matched_terms = tuple(dict.fromkeys(hits.get(aid, [])))
            out.append(self._make_match(rec, method, scores[aid], matched_terms))
        return out
