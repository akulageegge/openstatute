"""Command-line interface for OpenStatute (`python3 -m openstatute` / `openstatute`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

from . import __version__
from .corpus import AuthorityCorpus
from .verifier import (
    export_dpo_trace,
    verify_dual_pair,
    verify_response,
    write_dpo_traces_jsonl,
)


def _read_text_arg(inline: str | None, file_path: str | None, label: str) -> str:
    if inline is not None and file_path is not None:
        raise SystemExit(f"error: specify only one of --{label} or --{label}-file")
    if inline is not None:
        return inline
    if file_path is not None:
        return Path(file_path).read_text(encoding="utf-8")
    raise SystemExit(f"error: one of --{label} or --{label}-file is required")


def _cmd_info(args: argparse.Namespace) -> int:
    with AuthorityCorpus(corpus_path=args.corpus) as corpus:
        jurisdictions = Counter(r.jurisdiction for r in corpus.records)
        types = Counter(r.authority_type for r in corpus.records)
        payload = {
            "version": __version__,
            "corpus_path": str(corpus.corpus_path),
            "metadata": corpus.metadata,
            "authority_count": len(corpus),
            "jurisdictions": dict(sorted(jurisdictions.items())),
            "authority_types": dict(sorted(types.items())),
        }
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0

        print(f"OpenStatute v{__version__}")
        print(f"Corpus:       {corpus.metadata.get('corpus_name')} (as of {corpus.metadata.get('as_of_date')})")
        print(f"Authorities:  {len(corpus)}")
        print(f"Jurisdictions: {', '.join(f'{k} ({v})' for k, v in sorted(jurisdictions.items()))}")
        print(f"Types:        {', '.join(f'{k} ({v})' for k, v in sorted(types.items()))}")
        return 0


def _cmd_lookup(args: argparse.Namespace) -> int:
    with AuthorityCorpus(corpus_path=args.corpus) as corpus:
        match = corpus.lookup_by_citation(args.citation)
        if match is None:
            if args.json:
                print(json.dumps({"found": False, "query": args.citation}, indent=2))
            else:
                print(f"No matching authority found for citation: {args.citation}")
            return 1

        if args.json:
            print(json.dumps({"found": True, "match": match.to_citation_dict()}, indent=2, ensure_ascii=False))
            return 0

        rec = match.authority
        print(f"[{rec.authority_id}] {rec.citation}")
        print(f"Title:     {rec.title}")
        print(f"Status:    {rec.status} | Effective: {rec.effective_date} | Amended: {rec.amended_date}")
        print(f"Offsets:   [{match.char_start}:{match.char_end}] ({match.retrieval_method})")
        print(f"Key Span:  {match.key_excerpt}")
        return 0


def _cmd_search(args: argparse.Namespace) -> int:
    with AuthorityCorpus(corpus_path=args.corpus) as corpus:
        matches = corpus.search_fts(args.query, limit=args.limit)
        if args.json:
            print(
                json.dumps(
                    {"query": args.query, "count": len(matches), "matches": [m.to_citation_dict() for m in matches]},
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0

        if not matches:
            print(f"No matches for query: {args.query}")
            return 0

        for idx, m in enumerate(matches, start=1):
            print(f"{idx}. [{m.authority.authority_id}] {m.authority.citation} (BM25={m.score:.2f})")
            print(f"   {m.authority.title}")
            print(f"   Span [{m.char_start}:{m.char_end}]: {m.key_excerpt}")
        return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    response_text = _read_text_arg(args.response, args.response_file, "response")
    meta = {"finish_reason": args.finish_reason} if args.finish_reason is not None else {}

    with AuthorityCorpus(corpus_path=args.corpus) as corpus:
        res = verify_response(
            prompt_id=args.prompt_id,
            prompt_text=args.prompt,
            model_text=response_text,
            engine_meta=meta,
            corpus=corpus,
        )

        if args.export_dpo:
            trace = export_dpo_trace(args.prompt_id, args.prompt, args.model_name, response_text, res, corpus)
            if trace is not None:
                write_dpo_traces_jsonl([trace], args.export_dpo)

        if args.json:
            print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        else:
            status = "PASS" if res.passed else f"FAIL ({', '.join(res.failure_codes)})"
            print(f"Verdict:   {status}  [{res.elapsed_ms:.3f} ms]")
            print(f"Polarity:  {res.opening_polarity}")
            if res.cited_span:
                cs = res.cited_span
                print(
                    f"Authority: {cs['citation']} [{cs['authority_id']}] "
                    f"(offsets {cs['char_start']}:{cs['char_end']}, amended={cs['amended_date']})"
                )
                print(f"Span:      {cs['span_text']}")
            elif res.unverified_cases:
                print(f"Unverified Case(s): {', '.join(res.unverified_cases)}")
            for g in res.gates:
                if not g.passed:
                    for reason in g.reasons:
                        print(f"  - [{g.gate}] {reason}")

        if args.strict and not res.passed:
            return 1
        return 0


def _cmd_verify_pair(args: argparse.Namespace) -> int:
    resp_a = _read_text_arg(args.response_a, args.response_a_file, "response-a")
    resp_b = _read_text_arg(args.response_b, args.response_b_file, "response-b")
    meta_a = {"finish_reason": args.finish_reason_a} if args.finish_reason_a is not None else {}
    meta_b = {"finish_reason": args.finish_reason_b} if args.finish_reason_b is not None else {}

    with AuthorityCorpus(corpus_path=args.corpus) as corpus:
        dual = verify_dual_pair(
            prompt_id=args.prompt_id,
            prompt_text=args.prompt,
            engine_a_text=resp_a,
            engine_a_meta=meta_a,
            engine_b_text=resp_b,
            engine_b_meta=meta_b,
            corpus=corpus,
            engine_a_name=args.name_a,
            engine_b_name=args.name_b,
        )

        if args.export_dpo:
            traces = []
            t_a = export_dpo_trace(args.prompt_id, args.prompt, args.name_a, resp_a, dual.engine_a, corpus)
            t_b = export_dpo_trace(args.prompt_id, args.prompt, args.name_b, resp_b, dual.engine_b, corpus)
            if t_a is not None:
                traces.append(t_a)
            if t_b is not None:
                traces.append(t_b)
            if traces:
                write_dpo_traces_jsonl(traces, args.export_dpo)

        if args.json:
            print(json.dumps(dual.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(f"Action:                  {dual.recommended_action}")
            print(f"Cross-Model Disagreement: {dual.cross_engine_disagreement}")
            print(f"Correlated Dual Failure: {dual.correlated_dual_failure}")
            print(
                f"  {dual.engine_a_name}: "
                f"{'PASS' if dual.engine_a.passed else ', '.join(dual.engine_a.failure_codes)} "
                f"({dual.engine_a.elapsed_ms:.3f} ms)"
            )
            print(
                f"  {dual.engine_b_name}: "
                f"{'PASS' if dual.engine_b.passed else ', '.join(dual.engine_b.failure_codes)} "
                f"({dual.engine_b.elapsed_ms:.3f} ms)"
            )

        if args.strict and (not dual.engine_a.passed or not dual.engine_b.passed):
            return 1
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openstatute",
        description="OpenStatute: deterministic local statutory span verifier & legal AI audit CLI.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show bundled authority corpus metadata and counts.")
    p_info.add_argument("--corpus", default=None, help="Optional path to custom authority_corpus.json.")
    p_info.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_info.set_defaults(func=_cmd_info)

    p_lookup = sub.add_parser("lookup", help="Look up a primary authority by exact or alias citation.")
    p_lookup.add_argument("citation", help="Citation string, e.g. '8 Del. C. § 102(b)(7)(v)'.")
    p_lookup.add_argument("--corpus", default=None, help="Optional path to custom authority_corpus.json.")
    p_lookup.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_lookup.set_defaults(func=_cmd_lookup)

    p_search = sub.add_parser("search", help="Run SQLite FTS5 BM25 search over the local authority corpus.")
    p_search.add_argument("query", help="Natural-language search query.")
    p_search.add_argument("--limit", type=int, default=5, help="Maximum number of results (default: 5).")
    p_search.add_argument("--corpus", default=None, help="Optional path to custom authority_corpus.json.")
    p_search.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_search.set_defaults(func=_cmd_search)

    p_verify = sub.add_parser("verify", help="Verify a single model response through all 5 deterministic gates.")
    p_verify.add_argument("--prompt", required=True, help="User legal question / prompt text.")
    p_verify.add_argument("--response", default=None, help="Inline model response text.")
    p_verify.add_argument("--response-file", default=None, help="Path to file containing model response text.")
    p_verify.add_argument("--prompt-id", default="cli", help="Identifier attached to report metadata.")
    p_verify.add_argument("--model-name", default="model", help="Model label used when exporting DPO traces.")
    p_verify.add_argument("--finish-reason", default="stop", help="Generation finish_reason (e.g. stop, length).")
    p_verify.add_argument("--corpus", default=None, help="Optional path to custom authority_corpus.json.")
    p_verify.add_argument("--export-dpo", default=None, help="Optional JSONL path to export failure trace.")
    p_verify.add_argument("--strict", action="store_true", help="Exit with code 1 if verification fails.")
    p_verify.add_argument("--json", action="store_true", help="Emit full JSON verification report.")
    p_verify.set_defaults(func=_cmd_verify)

    p_pair = sub.add_parser("verify-pair", help="Audit two model responses with disagreement + span verification.")
    p_pair.add_argument("--prompt", required=True, help="User legal question / prompt text.")
    p_pair.add_argument("--response-a", default=None, help="Inline response from Model A.")
    p_pair.add_argument("--response-a-file", default=None, help="Path to Model A response file.")
    p_pair.add_argument("--response-b", default=None, help="Inline response from Model B.")
    p_pair.add_argument("--response-b-file", default=None, help="Path to Model B response file.")
    p_pair.add_argument("--name-a", default="model_a", help="Display name for Model A.")
    p_pair.add_argument("--name-b", default="model_b", help="Display name for Model B.")
    p_pair.add_argument("--finish-reason-a", default="stop", help="Finish reason for Model A.")
    p_pair.add_argument("--finish-reason-b", default="stop", help="Finish reason for Model B.")
    p_pair.add_argument("--prompt-id", default="cli-pair", help="Identifier attached to report metadata.")
    p_pair.add_argument("--corpus", default=None, help="Optional path to custom authority_corpus.json.")
    p_pair.add_argument("--export-dpo", default=None, help="Optional JSONL path to export failure traces.")
    p_pair.add_argument("--strict", action="store_true", help="Exit with code 1 if either response fails.")
    p_pair.add_argument("--json", action="store_true", help="Emit full JSON verification report.")
    p_pair.set_defaults(func=_cmd_verify_pair)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
