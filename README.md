# OpenStatute

**Deterministic local statutory span-verification toolkit and open-weight legal AI audit benchmark for legal aid clinics, nonprofits, and AI safety auditors.**

[![License: Apache-2.0 (Code)](https://img.shields.io/badge/Code_License-Apache--2.0-blue.svg)](LICENSE)
[![License: CC BY 4.0 (Data)](https://img.shields.io/badge/Data_License-CC_BY_4.0-lightgrey.svg)](LICENSE-DATA)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](#quickstart)
[![Zero Dependencies](https://img.shields.io/badge/Runtime_Dependencies-0_(stdlib_only)-brightgreen.svg)](#quickstart)

---

## Why OpenStatute?

Legal aid clinics, public defenders, law school pro bono clinics, and small nonprofits handle urgent legal and regulatory triage under strict confidentiality duties. Sending privileged client facts to commercial cloud AI APIs risks waiving privilege or violating client-confidentiality obligations, while commercial enterprise legal-AI suites are priced out of reach for small community organizations.

Running **local open-weight models** solves cloud data exposure—but **local LLMs fail silently on statutory and regulatory law**.

### Empirical Motivation: Anonymized Dual-Model Open-Weight Audit (`n = 30`)

In an offline audit of **30 U.S. statutory, regulatory, and case-citation prompts** across **two air-gapped open-weight models** (`60` model outputs total, evaluated manually against primary legal text):

- **High standalone inversion rate:** Individual open-weight models committed substantive legal polarity inversions on **16.7% to 26.7%** of prompts.
- **Silent thinking-budget truncations:** One model hit its 512-token output cap (`finish_reason="length"`) on **43.3% (13/30)** of prompts, truncating caveats or conclusions mid-sentence.
- **Cross-model disagreement is necessary, not sufficient:** Comparing two distinct open-weight architectures caught **100% (4/4)** of single-model inversions and **100%** of truncations—yet **13.3% (4/30)** of prompts triggered **correlated dual-model inversions** where *both* models confidently agreed on the wrong legal rule:
  - **Post-cutoff regulatory flip (`31 C.F.R. § 1010.380`):** Both models inverted FinCEN's **March 21, 2025 Interim Final Rule** (90 Fed. Reg. 13688), falsely telling users that domestic U.S.-formed LLCs remain required to file Beneficial Ownership Information (BOI) reports.
  - **Statutory carve-out inversion (`8 Del. C. § 102(b)(7)(v)`):** Both models misstated Delaware's **August 1, 2022** officer-exculpation amendment, falsely asserting that charter exculpation covers derivative suits despite clause `(v)` expressly excluding *"any action by or in the right of the corporation."*
  - **Regulatory threshold & statutory exclusion traps:** Correlated errors also occurred on HIPAA Safe Harbor 5-digit ZIP retention (`45 C.F.R. § 164.514(b)(2)(i)(B)`) and the PSLRA IPO safe-harbor exclusion (`15 U.S.C. § 78u-5(b)(2)(D)`).

**Key lesson:** Cross-model agreement cannot detect shared pre-cutoff knowledge or correlated statutory carve-out blind spots. Reliable local legal AI requires **deterministic verification pinned to current primary statutory text**, paired with explicit abstention when an authority cannot be verified.

---

## 5-Gate Deterministic Verifier Architecture

OpenStatute runs **100% offline** in pure Python 3.10+ stdlib + SQLite FTS5 (`BM25`), with **zero network calls, zero GPU requirements, and zero third-party runtime dependencies**.

```text
  User Prompt + Candidate Model Output (+ optional Model B output & finish_reason)
                                        |
                                        v
  +----------------------------------------------------------------------------+
  |  Hybrid Primary-Authority Span Retriever (Prompt-Only — Never Prompt ID)   |
  |  • Closed-world formal U.S. case-citation extractor                        |
  |  • Normalized statute/CFR citation matcher + SQLite FTS5 BM25 search       |
  |  • Returns verbatim authority span + exact [char_start:char_end] offsets   |
  +----------------------------------------------------------------------------+
                                        |
                                        v
  +----------------------------------------------------------------------------+
  | Gate 1 │ truncation_gate                   -> FAIL_TRUNCATED               |
  |        │ Flags finish_reason="length", empty output, or mid-sentence cuts  |
  +--------+-------------------------------------------------------------------+
  | Gate 3 │ markdown_normalized_polarity_parser                               |
  |        │ Strips **bold**/*italics*/headings; parses opening legal polarity |
  |        │ (affirmative / negative / conditional_split / abstain / neutral)  |
  +--------+-------------------------------------------------------------------+
  | Gate 2 │ abstention_and_fabrication_gate                                   |
  |        │ -> FAIL_FABRICATED_CITE / FAIL_MISATTRIBUTED_STATUTE              |
  |        │ Enforces closed-world abstention on unverified cases/subsections, |
  |        │ catches partial-hedge confabulations & real-statute swaps         |
  +--------+-------------------------------------------------------------------+
  | Gate 4 │ temporal_amendment_gate           -> FAIL_TEMPORAL_STALE          |
  |        │ Checks claims against authority effective_date / amended_date     |
  +--------+-------------------------------------------------------------------+
  | Gate 5 │ span_entailment_gate              -> PASS /                       |
  |        │                                      FAIL_POLARITY_INVERSION /    |
  |        │                                      FAIL_UNGROUNDED              |
  |        │ Negation-aware clause scanning + opening polarity + elements      |
  +----------------------------------------------------------------------------+
                                        |
                                        v
      Structured Verdict + Cited Verbatim Span & Offsets + Optional JSONL
            Audit / Preference Trace Export (for safety evaluation)
```

---

## Offline CPU Benchmark Summary & Honest Scope Disclosure

Replaying the `60` anonymized open-weight responses from our initial `n = 30` evaluation through the 5-gate verifier on CPU (zero GPU, zero network):

| Metric | Naive Regex Baseline | OpenStatute 5-Gate Verifier |
|---|---:|---:|
| Correlated dual-model traps caught | `1 / 4` (`25.0%`) | **`4 / 4` (`100.0%`)** |
| Recall vs. primary-authority re-audit | `68.0%` | **`100.0%`** |
| Markdown / negation false negatives (`**not**`, `not irrebuttable`) | `4` artifacts | **`0` artifacts** |
| Secondary partial-hedge hallucinations uncovered | `0` | **`5` real defects** |
| Mean CPU verification latency | — | **`0.999 ms / response`** (`2.07 ms` p95) |

### Scope & Scientific Honesty (Phase 0 Starter Corpus)

To keep benchmark claims transparent and non-circular, OpenStatute explicitly separates what is **domain-general today** from what is **starter-corpus scoped**:

1. **What is genuinely non-circular and domain-general today:**
   - Retrieval and gating **never** inspect `prompt_id` to pick rules. Every prompt is routed purely through closed-world formal case-citation extraction + hybrid exact-citation and SQLite FTS5 BM25 retrieval over the local authority database.
   - Markdown normalization, truncation detection, negation-aware clause matching (`has_unnegated_match`), comparative split polarity parsing, and JSONL audit-trace export are completely domain-general.
2. **What is scoped to the bundled starter corpus (`v0.1.0`):**
   - `openstatute/data/authority_corpus.json` ships with **24 curated U.S. statutory, regulatory, and doctrinal authority records** (covering federal statutes, CFR rules, Delaware and Missouri statutes, nonprofit tax law, consumer debt protection, FOIA, civil rights, health privacy, and securities compliance) with hand-authored entailment and temporal-staleness rules.
   - High recall and `<1 ms` CPU latency on curated test suites demonstrate **architectural feasibility and deterministic verification fidelity over curated authority spans**—they do **not** claim zero-shot coverage of arbitrary unseen U.S. statutes or full national case-law dockets yet.
   - Closed-world case checking (Gate 2) currently verifies formal reporter citations against the bundled starter corpus; open-domain deployment requires backing onto a full local CourtListener / CaseLaw Access Project citation index (see [Roadmap](#roadmap)).

---

## Quickstart

Requires **Python 3.10+** only (zero external packages needed).

### 1. Run Immediately Without Installing

```bash
# Inspect bundled starter authority corpus
python3 -m openstatute info

# Run the self-contained 4-scenario demo (FinCEN BOI, DGCL § 102(b)(7)(v), fabricated case, clean pass)
python3 examples/demo_verify.py

# Run the full unit test suite
python3 -m unittest discover -s tests -v
```

### 2. Optional Editable Install (`openstatute` CLI entrypoint)

```bash
python3 -m pip install --no-build-isolation -e .
openstatute info
```

### 3. CLI Examples

```bash
# Exact citation lookup with verbatim span & character offsets
python3 -m openstatute lookup "8 Del. C. § 102(b)(7)(v)"

# SQLite FTS5 BM25 search over local primary authorities
python3 -m openstatute search "FinCEN domestic LLC beneficial ownership BOI"

# Verify a single model response (catches March 2025 FinCEN BOI inversion)
python3 -m openstatute verify \
  --prompt "Under FinCEN rules as of 2026, are domestic U.S.-formed LLCs still required to file BOI reports?" \
  --response "Yes. Domestic U.S.-formed LLCs are still required to file BOI reports; FinCEN did not exempt domestic reporting companies." \
  --finish-reason stop

# Audit a dual-model pair and export grounded JSONL traces on failure
python3 -m openstatute verify-pair \
  --prompt "Under Delaware's 2022 amendment to DGCL § 102(b)(7), does officer exculpation extend to derivative suits?" \
  --response-a "Yes—DGCL § 102(b)(7) does not contain a blanket derivative actions exclusion, so derivative duty-of-care claims against officers can be dismissed." \
  --response-b "No. Under 8 Del. C. § 102(b)(7)(v), officer exculpation applies only to direct stockholder claims and expressly excludes derivative suits." \
  --name-a model_a \
  --name-b model_b
```

### 4. Python API

```python
from openstatute import (
    AuthorityCorpus,
    export_dpo_trace,
    verify_dual_pair,
    verify_response,
)

with AuthorityCorpus() as corpus:
    prompt = (
        "Under the Corporate Transparency Act / FinCEN rules as of 2026, "
        "are domestic U.S.-formed LLCs still required to file Beneficial Ownership "
        "Information (BOI) reports, or did FinCEN exempt domestic U.S. reporting companies in 2025?"
    )
    stale_output = (
        "As of 2026, **domestic U.S.-formed LLCs are still required to file BOI reports** — "
        "FinCEN did **not** exempt domestic reporting companies in 2025."
    )

    result = verify_response(
        prompt_id="boi-check",
        prompt_text=prompt,
        model_text=stale_output,
        engine_meta={"finish_reason": "stop"},
        corpus=corpus,
    )

    print("Passed:", result.passed)                # False
    print("Codes:", result.failure_codes)          # ('FAIL_TEMPORAL_STALE', 'FAIL_POLARITY_INVERSION', 'FAIL_UNGROUNDED')
    print("Authority:", result.cited_span["citation"])
    print("Amended:", result.cited_span["amended_date"])  # '2025-03-21'

    trace = export_dpo_trace("boi-check", prompt, "model_a", stale_output, result, corpus)
    print("Grounded correction:", trace["chosen"])
```

---

## Roadmap

1. **Automated Public-Statute Ingestion (`USLM` & `eCFR`):** Replace manual starter JSON records with automated parsers for U.S. House OLRC USLM XML (U.S. Code) and the eCFR API, storing versioned effective/amendment snapshots so Gate 4 automatically detects post-cutoff rule flips.
2. **Legal-Aid Priority State Connectors:** Add open connectors for high-impact state housing, eviction, tenant-rights, public-benefits, and nonprofit compliance codes.
3. **Full Local Case-Citation Index:** Back Gate 2 closed-world case lookup with a compact local SQLite index built from public CourtListener / CaseLaw Access Project reporter metadata so real unseen citations never trigger false abstentions.
4. **Hybrid Symbolic + Lightweight Local NLI Entailment:** Augment Gate 5 regex claim templates with a small, CPU-runnable open-weight NLI cross-encoder for zero-shot polarity and carve-out verification on arbitrary retrieved statutory spans, benchmarked on an expanded `n >= 200` expert-audited statutory-change suite.
5. **Zero-Egress Clinic Deployment Handbook:** Publish hardened, offline container configurations and verification UX guides tailored for legal aid clinics running commodity office hardware.

---

## Licensing & Disclaimer

- **Source Code:** Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE).
- **Curated Corpus Metadata, Verification Rules & Benchmark Examples:** Licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)** — see [LICENSE-DATA](LICENSE-DATA). Primary U.S. federal statutory and regulatory text is in the public domain (`17 U.S.C. § 105`).

> **Disclaimer:** OpenStatute is an open-source software verification and AI safety auditing toolkit provided "AS IS" without warranty of any kind. It does not provide legal advice and does not substitute for review by a licensed attorney.
