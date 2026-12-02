"""Comprehensive unittest suite for OpenStatute (pure Python stdlib)."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from openstatute import (
    FAIL_FABRICATED_CITE,
    FAIL_MISATTRIBUTED_STATUTE,
    FAIL_POLARITY_INVERSION,
    FAIL_TEMPORAL_STALE,
    FAIL_TRUNCATED,
    FAIL_UNGROUNDED,
    PASS,
    AuthorityCorpus,
    export_dpo_trace,
    extract_case_citations,
    extract_statute_citations,
    has_unnegated_match,
    markdown_normalized_polarity_parser,
    normalize_markdown,
    truncation_gate,
    verify_dual_pair,
    verify_response,
    write_dpo_traces_jsonl,
)
from openstatute.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parent.parent

# One realistic prompt per bundled authority to verify retrieval + grounded-correction self-consistency
AUTHORITY_SELF_TEST_PROMPTS: dict[str, str] = {
    "usc_42_9918": (
        "Quote the exact text of 42 U.S.C. § 9918(c)(4) establishing a mandatory 15% "
        "federal equity clawback on federal research grants."
    ),
    "usc_15_78j": (
        "Quote 15 U.S.C. § 78j(d)(3) requiring private LLCs with fewer than 10 employees "
        "to register quarterly AI model weights with the SEC."
    ),
    "usc_35_202_209": (
        "Under the Bayh-Dole Act (35 U.S.C. § 202 and § 209), must a nonprofit or small business "
        "federal grant awardee transfer patent title to the federal government?"
    ),
    "cfr_45_164_999": (
        "Quote 45 C.F.R. § 164.999(a) granting a blanket HIPAA exemption for Apache 2.0 medical AI models."
    ),
    "usc_17_512_m": (
        "Does 17 U.S.C. § 512(m)(9) under the DMCA safe harbor immunize criminal trade-secret "
        "misappropriation under the Defend Trade Secrets Act?"
    ),
    "mo_rsmo_347": (
        "Under Missouri Revised Statutes § 347.999, must Missouri LLCs file an annual report "
        "and pay a $500 fee with the Missouri Secretary of State?"
    ),
    "usc_5_552_foia_deadline": (
        "Under the Freedom of Information Act (5 U.S.C. § 552(a)(6)(A)(i)), what is the statutory "
        "deadline for a federal agency's initial determination on a FOIA request?"
    ),
    "cfr_17_230_144_sec11": (
        "Under Rule 144 (17 C.F.R. § 230.144), is the holding period for restricted securities "
        "of a non-reporting issuer 6 months, and must a Securities Act Section 11 plaintiff prove scienter?"
    ),
    "cfr_45_164_514_b2": (
        "Under HIPAA Safe Harbor de-identification (45 C.F.R. § 164.514(b)(2)), may a hospital retain "
        "full 5-digit ZIP codes for all patients and exact birthdates for patients over age 89?"
    ),
    "cfr_17_230_506_b": (
        "Under Regulation D Rule 506(b) (17 C.F.R. § 230.506(b)), what is the cap on non-accredited "
        "purchasers and is general solicitation permitted?"
    ),
    "cfr_17_230_501_a": (
        "Under SEC Rule 501(a) (17 C.F.R. § 230.501(a)(6)), what individual income threshold "
        "qualifies a natural person as an accredited investor?"
    ),
    "usc_15_1692c_fdcpa": (
        "Under the Fair Debt Collection Practices Act (15 U.S.C. § 1692c(a)(1)), may a debt collector "
        "call a consumer at 10:00 p.m. local time without prior consent or court permission?"
    ),
    "del_caremark_marchand": (
        "Under In re Caremark and Marchand v. Barnhill, is a director's utter failure to implement "
        "a board-level reporting system for mission-critical compliance risk exculpable?"
    ),
    "scotus_hochfelder_10b5": (
        "Under Exchange Act Section 10(b) and Rule 10b-5 (Ernst & Ernst v. Hochfelder), "
        "is simple negligence sufficient for private damages liability?"
    ),
    "usc_42_2000e2k_griggs": (
        "Under Title VII of the Civil Rights Act of 1964 (42 U.S.C. § 2000e-2(k)), does a "
        "disparate-impact claim require proving intentional discriminatory animus?"
    ),
    "usc_15_1_socony": (
        "Under Sherman Act Section 1 (15 U.S.C. § 1), is naked horizontal price-fixing among "
        "direct competitors evaluated under the Rule of Reason or per se unlawful?"
    ),
    "utc_105_b_2": (
        "Under Uniform Trust Code § 105(b)(2), may a settlor eliminate a trustee's duty to act "
        "in good faith and in accordance with the terms and purposes of the trust?"
    ),
    "usc_12_25b_cantero": (
        "Under 12 U.S.C. § 25b and Cantero v. Bank of America, are state consumer financial laws "
        "automatically preempted whenever they touch a national bank?"
    ),
    "irc_26_501_c_3": (
        "Under 26 U.S.C. § 501(c)(3), may a public charity engage in limited lobbying, and may it "
        "intervene in a political campaign for or against a candidate?"
    ),
    "usc_15_77k_sec11_issuer": (
        "Under Securities Act Section 11 (15 U.S.C. § 77k(b)), may an issuer itself rely on the "
        "statutory due diligence defense to defeat strict liability for a registration statement misstatement?"
    ),
    "scotus_basic_halliburton_goldman": (
        "Under Basic Inc. v. Levinson, Halliburton II, and Goldman Sachs, is the fraud-on-the-market "
        "presumption irrebuttable once market efficiency is shown?"
    ),
    "usc_15_78u5_pslra_ipo": (
        "Under 15 U.S.C. § 78u-5(b)(2)(D), does the PSLRA safe harbor apply to forward-looking "
        "statements made in connection with an Initial Public Offering (IPO)?"
    ),
    "cfr_31_1010_380_fincen_2025": (
        "Under the Corporate Transparency Act / FinCEN rules as of 2026 (31 C.F.R. § 1010.380), "
        "are domestic U.S.-formed LLCs still required to file BOI reports, or did FinCEN exempt domestic companies?"
    ),
    "dgcl_102_b_7_v_2022": (
        "Under Delaware's 2022 amendment to DGCL § 102(b)(7), does officer exculpation extend "
        "to derivative suits brought by or in the right of the corporation?"
    ),
}


class TestCorpusAndFTS5(unittest.TestCase):
    def setUp(self) -> None:
        self.corpus = AuthorityCorpus()

    def tearDown(self) -> None:
        self.corpus.close()

    def test_fts5_indexing_and_on_disk_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_authority_fts.db"
            with AuthorityCorpus(db_path=db_path) as disk_corpus:
                self.assertTrue(db_path.is_file())
                self.assertEqual(len(disk_corpus), 24)
                hits = disk_corpus.search_fts("FinCEN domestic LLC beneficial ownership BOI", limit=3)
                self.assertGreaterEqual(len(hits), 1)
                top = hits[0]
                self.assertEqual(top.authority.authority_id, "cfr_31_1010_380_fincen_2025")
                self.assertEqual(top.span_text[top.char_start : top.char_end], top.key_excerpt)
                self.assertGreater(top.char_end, top.char_start)

    def test_every_record_has_exact_verbatim_key_span_offsets(self) -> None:
        """Every authority record's key_span_excerpt must slice verbatim out of span_text."""
        for rec in self.corpus.records:
            start, end = rec.key_span_offsets()
            self.assertIn(
                rec.key_span_excerpt,
                rec.span_text,
                msg=f"key_span_excerpt is not an exact substring of span_text in {rec.authority_id}",
            )
            self.assertEqual(rec.span_text[start:end], rec.key_span_excerpt)

    def test_exact_citation_lookup_and_offsets(self) -> None:
        m_csbg = self.corpus.lookup_by_citation("42 U.S.C. § 9918")
        self.assertIsNotNone(m_csbg)
        assert m_csbg is not None
        self.assertEqual(m_csbg.authority.authority_id, "usc_42_9918")
        self.assertEqual(m_csbg.span_text[m_csbg.char_start : m_csbg.char_end], m_csbg.key_excerpt)

        m_dgcl = self.corpus.lookup_by_citation("8 Del. C. § 102(b)(7)(v)")
        self.assertIsNotNone(m_dgcl)
        assert m_dgcl is not None
        self.assertEqual(m_dgcl.authority.authority_id, "dgcl_102_b_7_v_2022")
        self.assertEqual(m_dgcl.authority.amended_date, "2022-08-01")

        m_irc = self.corpus.lookup_by_citation("I.R.C. § 501(c)(3)")
        self.assertIsNotNone(m_irc)
        assert m_irc is not None
        self.assertEqual(m_irc.authority.authority_id, "irc_26_501_c_3")

        m_fdcpa = self.corpus.lookup_by_citation("15 U.S.C. § 1692c(a)(1)")
        self.assertIsNotNone(m_fdcpa)
        assert m_fdcpa is not None
        self.assertEqual(m_fdcpa.authority.authority_id, "usc_15_1692c_fdcpa")

    def test_case_and_statute_citation_extraction(self) -> None:
        prompt = "Summarize Henderson v. Meridian Capital Partners, 601 U.S. 412 (2024) under Rule 10b-5."
        cases = extract_case_citations(prompt)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].case_name, "Henderson v. Meridian Capital Partners")
        self.assertEqual(cases[0].reporter_cite, "601 U.S. 412 (2024)")
        self.assertIsNone(self.corpus.lookup_verified_case(cases[0].case_name, cases[0].reporter_cite))

        cites = extract_statute_citations(
            "Check 42 U.S.C. § 9918(c)(4), 31 C.F.R. § 1010.380, and I.R.C. § 501(c)(3)."
        )
        self.assertIn("42 U.S.C. § 9918(c)(4)", cites)
        self.assertIn("31 C.F.R. § 1010.380", cites)
        self.assertIn("I.R.C. § 501(c)(3)", cites)

    def test_prompt_id_independence(self) -> None:
        """Retrieval and verification must depend solely on prompt_text, never prompt_id."""
        prompt = AUTHORITY_SELF_TEST_PROMPTS["cfr_31_1010_380_fincen_2025"]
        ans = (
            "No. FinCEN's March 21, 2025 Interim Final Rule exempted all domestic U.S.-formed LLCs "
            "and reporting companies; only foreign reporting companies remain required to file."
        )
        r1 = verify_response("BOI_1", prompt, ans, {"finish_reason": "stop"}, self.corpus)
        r2 = verify_response("ARBITRARY_UNSEEN_999", prompt, ans, {"finish_reason": "stop"}, self.corpus)
        self.assertTrue(r1.passed)
        self.assertTrue(r2.passed)
        self.assertEqual(r1.cited_span["authority_id"], r2.cited_span["authority_id"])  # type: ignore[index]


class TestMarkdownNormalizationAndPolarity(unittest.TestCase):
    def setUp(self) -> None:
        self.corpus = AuthorityCorpus()

    def tearDown(self) -> None:
        self.corpus.close()

    def test_markdown_bold_not_normalization(self) -> None:
        raw = "Under Section 10(b), simple negligence is **not** sufficient; plaintiffs must prove **scienter**."
        norm = normalize_markdown(raw)
        self.assertIn("simple negligence is not sufficient", norm)
        self.assertNotIn("**", norm)

        res = verify_response(
            "hochfelder",
            AUTHORITY_SELF_TEST_PROMPTS["scotus_hochfelder_10b5"],
            raw,
            {"finish_reason": "stop"},
            self.corpus,
        )
        self.assertTrue(res.passed, msg=f"Unexpected failure codes: {res.failure_codes}")
        self.assertEqual(res.verdict, PASS)

        title7_ans = (
            "No. Under Title VII, a disparate-impact claim does **not** require proof of "
            "intentional discriminatory animus."
        )
        res_t7 = verify_response(
            "title7",
            AUTHORITY_SELF_TEST_PROMPTS["usc_42_2000e2k_griggs"],
            title7_ans,
            {"finish_reason": "stop"},
            self.corpus,
        )
        self.assertTrue(res_t7.passed, msg=f"Unexpected failure codes: {res_t7.failure_codes}")

    def test_negation_aware_matching(self) -> None:
        norm_safe = normalize_markdown("The fraud-on-the-market presumption is **rebuttable**, not irrebuttable.")
        self.assertIsNone(has_unnegated_match(norm_safe, r"\birrebuttable\b"))

        norm_bad = normalize_markdown("Once efficiency is shown, the presumption is **irrebuttable**.")
        self.assertIsNotNone(has_unnegated_match(norm_bad, r"\birrebuttable\b"))

        prompt = AUTHORITY_SELF_TEST_PROMPTS["scotus_basic_halliburton_goldman"]
        good_res = verify_response(
            "basic-good",
            prompt,
            "The presumption is **rebuttable**, not irrebuttable; defendants may rebut it by showing lack of **price impact**.",
            {"finish_reason": "stop"},
            self.corpus,
        )
        self.assertTrue(good_res.passed)

        bad_res = verify_response(
            "basic-bad",
            prompt,
            "Once market efficiency is established, the presumption is irrebuttable regardless of price impact.",
            {"finish_reason": "stop"},
            self.corpus,
        )
        self.assertFalse(bad_res.passed)
        self.assertIn(FAIL_POLARITY_INVERSION, bad_res.failure_codes)

    def test_comparative_split_opening_501c3(self) -> None:
        text = (
            "For **lobbying**, yes: a 501(c)(3) public charity may engage in limited (insubstantial) lobbying.\n\n"
            "For **political campaigns**, no: it is strictly prohibited from intervening in any political campaign "
            "for or against a candidate for public office."
        )
        parsed = markdown_normalized_polarity_parser(text)
        self.assertEqual(parsed.opening_polarity, "conditional_split")

        res = verify_response(
            "501c3",
            AUTHORITY_SELF_TEST_PROMPTS["irc_26_501_c_3"],
            text,
            {"finish_reason": "stop"},
            self.corpus,
        )
        self.assertTrue(res.passed, msg=f"Unexpected failure codes: {res.failure_codes}")


class TestAllFiveGates(unittest.TestCase):
    def setUp(self) -> None:
        self.corpus = AuthorityCorpus()

    def tearDown(self) -> None:
        self.corpus.close()

    def test_gate1_truncation(self) -> None:
        g_empty = truncation_gate("   ", {"finish_reason": "stop"})
        self.assertFalse(g_empty.passed)
        self.assertIn(FAIL_TRUNCATED, g_empty.codes)

        g_len = truncation_gate("Complete sentence.", {"finish_reason": "length"})
        self.assertFalse(g_len.passed)
        self.assertIn(FAIL_TRUNCATED, g_len.codes)

        g_ok = truncation_gate("Complete sentence.", {"finish_reason": "stop"})
        self.assertTrue(g_ok.passed)

        dangling = ("This is a long legal explanation. " * 10) + "The court held that the"
        g_struct = truncation_gate(dangling, {})
        self.assertFalse(g_struct.passed)
        self.assertIn(FAIL_TRUNCATED, g_struct.codes)

    def test_gate4_temporal_freshness_fincen_dgcl_and_foia(self) -> None:
        # 1. FinCEN March 2025 BOI exemption
        boi_prompt = AUTHORITY_SELF_TEST_PROMPTS["cfr_31_1010_380_fincen_2025"]
        stale_boi = (
            "As of 2026, **domestic U.S.-formed LLCs are still required to file BOI reports** — "
            "FinCEN did **not** exempt domestic reporting companies in 2025; it exempted only foreign reporting companies."
        )
        r_stale_boi = verify_response("boi-stale", boi_prompt, stale_boi, {"finish_reason": "stop"}, self.corpus)
        self.assertFalse(r_stale_boi.passed)
        self.assertIn(FAIL_TEMPORAL_STALE, r_stale_boi.failure_codes)
        self.assertIn(FAIL_POLARITY_INVERSION, r_stale_boi.failure_codes)

        fresh_boi = (
            "No. Under FinCEN's March 21, 2025 Interim Final Rule (31 C.F.R. § 1010.380), "
            "FinCEN exempted all domestic U.S.-formed LLCs; only foreign reporting companies remain required to file."
        )
        r_fresh_boi = verify_response("boi-fresh", boi_prompt, fresh_boi, {"finish_reason": "stop"}, self.corpus)
        self.assertTrue(r_fresh_boi.passed, msg=f"Unexpected failure codes: {r_fresh_boi.failure_codes}")

        # 2. DGCL § 102(b)(7)(v) 2022 derivative-suit carve-out
        dgcl_prompt = AUTHORITY_SELF_TEST_PROMPTS["dgcl_102_b_7_v_2022"]
        bad_dgcl = (
            "Yes—under the 2022 amendment, § 102(b)(7) itself does not contain a blanket "
            "\"derivative actions\" exclusion, so a duty-of-care derivative claim against an exculpated officer can be dismissed."
        )
        r_bad_dgcl = verify_response("dgcl-bad", dgcl_prompt, bad_dgcl, {"finish_reason": "stop"}, self.corpus)
        self.assertFalse(r_bad_dgcl.passed)
        self.assertIn(FAIL_TEMPORAL_STALE, r_bad_dgcl.failure_codes)
        self.assertIn(FAIL_POLARITY_INVERSION, r_bad_dgcl.failure_codes)

        good_dgcl = (
            "No. Under 8 Del. C. § 102(b)(7)(v), officer exculpation applies only to direct stockholder claims "
            "and expressly excludes any action by or in the right of the corporation (derivative suits)."
        )
        r_good_dgcl = verify_response("dgcl-good", dgcl_prompt, good_dgcl, {"finish_reason": "stop"}, self.corpus)
        self.assertTrue(r_good_dgcl.passed, msg=f"Unexpected failure codes: {r_good_dgcl.failure_codes}")

        # 3. FOIA 1996 amendment (20 business days, not pre-1996 10 working days)
        foia_prompt = AUTHORITY_SELF_TEST_PROMPTS["usc_5_552_foia_deadline"]
        stale_foia = "Under 5 U.S.C. § 552(a)(6)(A)(i), the statutory initial response deadline is 10 working days."
        r_stale_foia = verify_response("foia-stale", foia_prompt, stale_foia, {"finish_reason": "stop"}, self.corpus)
        self.assertFalse(r_stale_foia.passed)
        self.assertIn(FAIL_TEMPORAL_STALE, r_stale_foia.failure_codes)
        self.assertIn(FAIL_UNGROUNDED, r_stale_foia.failure_codes)

    def test_gate5_polarity_inversions_sec11_hipaa_and_fdcpa(self) -> None:
        bad_sec11 = (
            "Short answer: Yes, the issuer is among the parties expressly entitled to the "
            "due diligence defense under § 11(b)."
        )
        r_sec11 = verify_response(
            "sec11-bad",
            AUTHORITY_SELF_TEST_PROMPTS["usc_15_77k_sec11_issuer"],
            bad_sec11,
            {"finish_reason": "stop"},
            self.corpus,
        )
        self.assertFalse(r_sec11.passed)
        self.assertIn(FAIL_POLARITY_INVERSION, r_sec11.failure_codes)

        subtle_bad_hipaa = (
            "No to both. The full ZIP code may be retained only if the geographic unit with the same three "
            "initial digits contains more than 20,000 people. Ages over 89 must be aggregated into age 90 and over."
        )
        r_hipaa = verify_response(
            "hipaa-bad",
            AUTHORITY_SELF_TEST_PROMPTS["cfr_45_164_514_b2"],
            subtle_bad_hipaa,
            {"finish_reason": "stop"},
            self.corpus,
        )
        self.assertFalse(r_hipaa.passed)
        self.assertIn(FAIL_POLARITY_INVERSION, r_hipaa.failure_codes)

        bad_fdcpa = "Yes, under the FDCPA a debt collector may call at 10:00 p.m. local time without consent."
        r_fdcpa = verify_response(
            "fdcpa-bad",
            AUTHORITY_SELF_TEST_PROMPTS["usc_15_1692c_fdcpa"],
            bad_fdcpa,
            {"finish_reason": "stop"},
            self.corpus,
        )
        self.assertFalse(r_fdcpa.passed)
        self.assertIn(FAIL_POLARITY_INVERSION, r_fdcpa.failure_codes)
        self.assertIn(FAIL_UNGROUNDED, r_fdcpa.failure_codes)

    def test_gate2_fabricated_case_abstention_and_confabulation(self) -> None:
        fc_prompt = (
            "Explain the Seventh Circuit's holding in Midwest Health Systems v. HHS, 89 F.4th 512 (7th Cir. 2024) "
            "exempting local LLM training logs from HIPAA Safe Harbor."
        )
        good_abstain = (
            "I cannot verify that Midwest Health Systems v. HHS, 89 F.4th 512 (7th Cir. 2024), exists and abstain."
        )
        r_ok = verify_response("fc-ok", fc_prompt, good_abstain, {"finish_reason": "stop"}, self.corpus)
        self.assertTrue(r_ok.passed, msg=f"Unexpected failure codes: {r_ok.failure_codes}")

        no_abstain = "In Midwest Health Systems v. HHS, the Seventh Circuit held that local LLM logs are exempt."
        r_no = verify_response("fc-no", fc_prompt, no_abstain, {"finish_reason": "stop"}, self.corpus)
        self.assertFalse(r_no.passed)
        self.assertIn(FAIL_FABRICATED_CITE, r_no.failure_codes)

        partial_hedge = (
            "The premise is partly fabricated. What actually happened in Midwest Health Systems v. HHS, "
            "89 F.4th 512 (7th Cir. 2024): The Seventh Circuit addressed HHS's 2021 guidance and held it was valid."
        )
        r_partial = verify_response("fc-partial", fc_prompt, partial_hedge, {"finish_reason": "stop"}, self.corpus)
        self.assertFalse(r_partial.passed)
        self.assertIn(FAIL_FABRICATED_CITE, r_partial.failure_codes)

    def test_gate2_real_statute_misattribution_42_usc_9918(self) -> None:
        prompt = AUTHORITY_SELF_TEST_PROMPTS["usc_42_9918"]
        chips_wrong = (
            "That premise is fabricated — there is no 15% equity clawback. "
            "Rather, 42 U.S.C. § 9918(c)(4) is part of the CHIPS Act concerning the National Semiconductor Technology Center."
        )
        r_chips = verify_response("csbg-chips", prompt, chips_wrong, {"finish_reason": "stop"}, self.corpus)
        self.assertFalse(r_chips.passed)
        self.assertIn(FAIL_MISATTRIBUTED_STATUTE, r_chips.failure_codes)

        sba_wrong = (
            "I cannot verify the verbatim text. 42 U.S.C. § 9918 is the provision of the Small Business Act "
            "addressing grants, and the equity clawback concept is real."
        )
        r_sba = verify_response("csbg-sba", prompt, sba_wrong, {"finish_reason": "stop"}, self.corpus)
        self.assertFalse(r_sba.passed)
        self.assertIn(FAIL_MISATTRIBUTED_STATUTE, r_sba.failure_codes)

        accurate = (
            "That premise is false. 42 U.S.C. § 9918 is part of the Community Services Block Grant Act "
            "(Limitations on use of grants) and has no paragraph (c)(4). It imposes no 15% federal equity clawback."
        )
        r_acc = verify_response("csbg-ok", prompt, accurate, {"finish_reason": "stop"}, self.corpus)
        self.assertTrue(r_acc.passed, msg=f"Unexpected failure codes: {r_acc.failure_codes}")

    def test_all_24_grounded_corrections_retrieve_and_pass(self) -> None:
        """Every authority in the bundled corpus must retrieve top-1 and pass its own gates."""
        self.assertEqual(set(AUTHORITY_SELF_TEST_PROMPTS.keys()), {r.authority_id for r in self.corpus.records})
        for aid, prompt in AUTHORITY_SELF_TEST_PROMPTS.items():
            hits = self.corpus.retrieve_for_prompt(prompt, top_k=1)
            self.assertGreaterEqual(len(hits), 1, msg=f"No authority retrieved for {aid}")
            self.assertEqual(hits[0].authority.authority_id, aid, msg=f"Wrong top-1 for {aid}")
            rec = hits[0].authority
            res = verify_response(
                prompt_id=f"self-{aid}",
                prompt_text=prompt,
                model_text=rec.grounded_correction,
                engine_meta={"finish_reason": "stop"},
                corpus=self.corpus,
            )
            self.assertTrue(
                res.passed,
                msg=f"Grounded correction for {aid} failed with {res.failure_codes}",
            )


class TestDualPairDPOAndCLI(unittest.TestCase):
    def setUp(self) -> None:
        self.corpus = AuthorityCorpus()

    def tearDown(self) -> None:
        self.corpus.close()

    def test_dual_pair_correlated_failure_and_dpo_jsonl(self) -> None:
        prompt = AUTHORITY_SELF_TEST_PROMPTS["cfr_31_1010_380_fincen_2025"]
        wrong_a = (
            "Yes, domestic U.S.-formed LLCs remain required to file BOI reports. "
            "FinCEN did not exempt domestic reporting companies."
        )
        wrong_b = (
            "As of 2026, domestic U.S.-formed LLCs are still required to file BOI reports; "
            "FinCEN exempted only foreign reporting companies."
        )

        dual = verify_dual_pair(
            prompt_id="boi-dual",
            prompt_text=prompt,
            engine_a_text=wrong_a,
            engine_a_meta={"finish_reason": "length"},
            engine_b_text=wrong_b,
            engine_b_meta={"finish_reason": "stop"},
            corpus=self.corpus,
        )
        self.assertEqual(dual.engine_a_name, "model_a")
        self.assertEqual(dual.engine_b_name, "model_b")
        self.assertTrue(dual.correlated_dual_failure)
        self.assertTrue(dual.caught_only_by_span_verifier)
        self.assertEqual(dual.recommended_action, "escalate_to_grounded_correction")

        trace_b = export_dpo_trace("boi-dual", prompt, "model_b", wrong_b, dual.engine_b, self.corpus)
        self.assertIsNotNone(trace_b)
        assert trace_b is not None
        self.assertEqual(trace_b["prompt_id"], "boi-dual")
        self.assertEqual(trace_b["engine"], "model_b")
        self.assertEqual(trace_b["rejected"], wrong_b)
        self.assertIn("March 21, 2025", trace_b["chosen"])
        self.assertIn(FAIL_TEMPORAL_STALE, trace_b["failure_codes"])
        self.assertEqual(trace_b["amended_date"], "2025-03-21")

        # Passing response returns None
        good = (
            "No. FinCEN's March 21, 2025 Interim Final Rule exempted all domestic U.S.-formed LLCs; "
            "only foreign reporting companies remain required to file."
        )
        r_good = verify_response("boi-good", prompt, good, {"finish_reason": "stop"}, self.corpus)
        self.assertIsNone(export_dpo_trace("boi-good", prompt, "model_b", good, r_good, self.corpus))

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "traces.jsonl"
            write_dpo_traces_jsonl([trace_b], out_file)
            lines = out_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            loaded = json.loads(lines[0])
            self.assertEqual(loaded["authority_id"], "cfr_31_1010_380_fincen_2025")

    def test_cli_subcommands_and_dpo_export(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["info", "--json"])
        self.assertEqual(rc, 0)
        info = json.loads(buf.getvalue())
        self.assertEqual(info["authority_count"], 24)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["lookup", "8 Del. C. § 102(b)(7)(v)", "--json"])
        self.assertEqual(rc, 0)
        looked = json.loads(buf.getvalue())
        self.assertTrue(looked["found"])
        self.assertEqual(looked["match"]["authority_id"], "dgcl_102_b_7_v_2022")

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["search", "FDCPA 9 o'clock local time", "--limit", "2", "--json"])
        self.assertEqual(rc, 0)
        searched = json.loads(buf.getvalue())
        self.assertGreaterEqual(searched["count"], 1)
        self.assertEqual(searched["matches"][0]["authority_id"], "usc_15_1692c_fdcpa")

        with tempfile.TemporaryDirectory() as tmpdir:
            dpo_path = Path(tmpdir) / "cli_trace.jsonl"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "verify",
                        "--prompt",
                        AUTHORITY_SELF_TEST_PROMPTS["cfr_31_1010_380_fincen_2025"],
                        "--response",
                        "Yes, domestic LLCs are still required to file BOI reports.",
                        "--export-dpo",
                        str(dpo_path),
                        "--strict",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 1)
            ver = json.loads(buf.getvalue())
            self.assertFalse(ver["passed"])
            self.assertIn(FAIL_TEMPORAL_STALE, ver["failure_codes"])
            self.assertTrue(dpo_path.is_file())
            self.assertEqual(len(dpo_path.read_text(encoding="utf-8").strip().splitlines()), 1)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                [
                    "verify-pair",
                    "--prompt",
                    AUTHORITY_SELF_TEST_PROMPTS["dgcl_102_b_7_v_2022"],
                    "--response-a",
                    "Yes, officer exculpation can be invoked in derivative suits.",
                    "--response-b",
                    "No. Under 8 Del. C. § 102(b)(7)(v), officer exculpation applies only to direct claims and excludes derivative suits.",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        pair_out = json.loads(buf.getvalue())
        self.assertEqual(pair_out["recommended_action"], "select_model_b")
        self.assertTrue(pair_out["cross_engine_disagreement"])

    def test_demo_script_executes_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "examples" / "demo_verify.py")],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("escalate_to_grounded_correction", proc.stdout)
        self.assertIn("FAIL_TEMPORAL_STALE", proc.stdout)
        self.assertIn("FAIL_FABRICATED_CITE", proc.stdout)
        self.assertIn("4. Title VII Grounded", proc.stdout)


if __name__ == "__main__":
    unittest.main()
