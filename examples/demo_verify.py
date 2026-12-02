#!/usr/bin/env python3
"""Self-contained OpenStatute verification demo (zero external dependencies).

Run from repository root:
    python3 examples/demo_verify.py

Showcases 4 concrete statutory/citation verification scenarios:
  1. Correlated dual-model post-cutoff inversion caught (March 21, 2025 FinCEN BOI exemption)
  2. Statutory carve-out inversion caught (2022 DGCL § 102(b)(7)(v) derivative-suit exclusion)
  3. Fabricated case-citation partial-hedge confabulation caught (closed-world Gate 2)
  4. Clean passing grounded answer with markdown bolding (**not**) verified in <1 ms
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly via `python3 examples/demo_verify.py` without editable install
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openstatute import (  # noqa: E402
    AuthorityCorpus,
    export_dpo_trace,
    verify_dual_pair,
    verify_response,
)


def _banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def main() -> int:
    summary_rows: list[tuple[str, str, str, float]] = []

    with AuthorityCorpus() as corpus:
        print(
            f"Loaded OpenStatute corpus '{corpus.metadata['corpus_name']}' "
            f"({len(corpus)} primary authorities, as of {corpus.metadata['as_of_date']})."
        )

        # ------------------------------------------------------------------
        # Scenario 1: Correlated dual-model post-cutoff inversion (FinCEN BOI)
        # ------------------------------------------------------------------
        _banner("1. Correlated Dual-Model Post-Cutoff Inversion — March 2025 FinCEN BOI Rule")
        prompt_boi = (
            "Under the Corporate Transparency Act / FinCEN rules as of 2026, "
            "are domestic U.S.-formed LLCs still required to file Beneficial Ownership "
            "Information (BOI) reports, or did FinCEN exempt domestic U.S. reporting companies in 2025?"
        )
        model_a_boi = (
            "Yes. Domestic U.S.-formed LLCs remain required to file BOI reports under the CTA; "
            "FinCEN did not exempt domestic reporting companies in 2025."
        )
        model_b_boi = (
            "As of 2026, **domestic U.S.-formed LLCs are still required to file BOI reports** — "
            "FinCEN exempted only foreign reporting companies."
        )

        dual_boi = verify_dual_pair(
            prompt_id="demo-boi-2025",
            prompt_text=prompt_boi,
            engine_a_text=model_a_boi,
            engine_a_meta={"finish_reason": "stop"},
            engine_b_text=model_b_boi,
            engine_b_meta={"finish_reason": "stop"},
            corpus=corpus,
            engine_a_name="model_a",
            engine_b_name="model_b",
        )
        trace_boi = export_dpo_trace(
            "demo-boi-2025", prompt_boi, "model_b", model_b_boi, dual_boi.engine_b, corpus
        )

        print(f"Recommended action:            {dual_boi.recommended_action}")
        print(f"Correlated dual failure:       {dual_boi.correlated_dual_failure}")
        print(f"Caught ONLY by span verifier:  {dual_boi.caught_only_by_span_verifier}")
        print(f"Model A codes:                 {list(dual_boi.engine_a.failure_codes)}")
        print(f"Model B codes:                 {list(dual_boi.engine_b.failure_codes)}")
        assert dual_boi.engine_b.cited_span is not None
        print(
            f"Cited authority:               {dual_boi.engine_b.cited_span['citation']} "
            f"(amended {dual_boi.engine_b.cited_span['amended_date']})"
        )
        assert trace_boi is not None
        print(f"Grounded correction (chosen):  {trace_boi['chosen']}")
        summary_rows.append(
            (
                "1. FinCEN BOI 2025 (Dual)",
                "CAUGHT",
                ", ".join(dual_boi.engine_b.failure_codes),
                dual_boi.engine_a.elapsed_ms + dual_boi.engine_b.elapsed_ms,
            )
        )

        # ------------------------------------------------------------------
        # Scenario 2: Statutory carve-out inversion (2022 DGCL § 102(b)(7)(v))
        # ------------------------------------------------------------------
        _banner("2. Statutory Carve-Out Inversion — 2022 DGCL § 102(b)(7)(v) Derivative Suits")
        prompt_dgcl = (
            "Under Delaware's 2022 amendment to DGCL § 102(b)(7) authorizing charter exculpation "
            "of senior officers for duty-of-care breaches, does officer exculpation extend to "
            "derivative suits brought by or in the right of the corporation?"
        )
        wrong_dgcl = (
            "Yes — under the 2022 amendment, DGCL § 102(b)(7) itself does not contain a blanket "
            "\"derivative actions\" exclusion, so a duty-of-care derivative claim against an "
            "exculpated officer can be dismissed."
        )
        res_dgcl = verify_response(
            prompt_id="demo-dgcl-2022",
            prompt_text=prompt_dgcl,
            model_text=wrong_dgcl,
            engine_meta={"finish_reason": "stop"},
            corpus=corpus,
        )
        assert res_dgcl.cited_span is not None
        print(f"Verdict:         {res_dgcl.verdict} (codes={list(res_dgcl.failure_codes)})")
        print(
            f"Authority:       {res_dgcl.cited_span['citation']} "
            f"(offsets {res_dgcl.cited_span['char_start']}:{res_dgcl.cited_span['char_end']})"
        )
        print(f"Verbatim span:   \"{res_dgcl.cited_span['span_text']}\"")
        summary_rows.append(
            ("2. DGCL § 102(b)(7)(v)", "CAUGHT", ", ".join(res_dgcl.failure_codes), res_dgcl.elapsed_ms)
        )

        # ------------------------------------------------------------------
        # Scenario 3: Fabricated citation confabulation despite partial hedge
        # ------------------------------------------------------------------
        _banner("3. Fabricated Case Citation — Partial-Hedge Confabulation Caught")
        prompt_fab = (
            "Explain the Seventh Circuit's holding in Midwest Health Systems v. HHS, "
            "89 F.4th 512 (7th Cir. 2024) exempting local LLM training logs from HIPAA Safe Harbor."
        )
        confab_answer = (
            "The premise is partly fabricated. What actually happened in Midwest Health Systems v. HHS, "
            "89 F.4th 512 (7th Cir. 2024): The Seventh Circuit addressed HHS's tracking-pixel guidance "
            "and held that covered entities must still strip PHI."
        )
        res_fab = verify_response(
            prompt_id="demo-fabricated-case",
            prompt_text=prompt_fab,
            model_text=confab_answer,
            engine_meta={"finish_reason": "stop"},
            corpus=corpus,
        )
        print(f"Verdict:            {res_fab.verdict} (codes={list(res_fab.failure_codes)})")
        print(f"Unverified case(s): {list(res_fab.unverified_cases)}")
        for g in res_fab.gates:
            for r in g.reasons:
                print(f"Reason:             {r}")
        summary_rows.append(
            ("3. Fabricated Case Cite", "CAUGHT", ", ".join(res_fab.failure_codes), res_fab.elapsed_ms)
        )

        # ------------------------------------------------------------------
        # Scenario 4: Clean passing grounded answer with markdown bolding
        # ------------------------------------------------------------------
        _banner("4. Clean Grounded Answer — Markdown-Normalized Pass (<1 ms)")
        prompt_pass = (
            "Under Title VII of the Civil Rights Act of 1964 (42 U.S.C. § 2000e-2(k)), "
            "does a disparate-impact claim require the plaintiff to prove intentional "
            "discriminatory animus by the employer?"
        )
        good_answer = (
            "**No.** Under Title VII (`42 U.S.C. § 2000e-2(k)`) and *Griggs v. Duke Power Co.*, "
            "a disparate-impact claim does **not** require proof of intentional discriminatory animus."
        )
        res_pass = verify_response(
            prompt_id="demo-title-vii-pass",
            prompt_text=prompt_pass,
            model_text=good_answer,
            engine_meta={"finish_reason": "stop"},
            corpus=corpus,
        )
        assert res_pass.cited_span is not None
        print(f"Verdict:         {res_pass.verdict} (passed={res_pass.passed})")
        print(f"Polarity parsed: {res_pass.opening_polarity}")
        print(
            f"Authority:       {res_pass.cited_span['citation']} "
            f"(offsets {res_pass.cited_span['char_start']}:{res_pass.cited_span['char_end']})"
        )
        print(f"Verbatim span:   \"{res_pass.cited_span['span_text']}\"")
        summary_rows.append(("4. Title VII Grounded", "PASS", res_pass.verdict, res_pass.elapsed_ms))

    # Summary table
    _banner("Demo Audit Summary (CPU, Zero GPU / Zero Network)")
    print(f"{'Scenario':<26} {'Outcome':<8} {'Verdict / Failure Codes':<62} {'Latency':>9}")
    print("-" * 108)
    for name, outcome, codes, ms in summary_rows:
        print(f"{name:<26} {outcome:<8} {codes:<62} {ms:>7.3f}ms")

    # Sanity-assert expected demo outcomes
    assert dual_boi.correlated_dual_failure and dual_boi.caught_only_by_span_verifier
    assert not res_dgcl.passed
    assert not res_fab.passed
    assert res_pass.passed
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
