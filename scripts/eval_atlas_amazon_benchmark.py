#!/usr/bin/env python3
"""Atlas evaluation harness for the Amazon 1P vs 3P benchmark.

Scores actual Atlas (or agent) answers against the benchmark ground truth and
all four traps:
  1. Uneven freshness (Dec 1-7: 1P through Dec 5 vs 3P through Dec 3)
  2. No summing across accounts (1P vs 3P on different bases)
  3. Exact account names ("Amazon Vendor" / "Amazon Seller", not "Amazon")
  4. Empty is not zero (September is unmeasured, not $0)
  + Item-level checks (1P-only, undated rows, unmatched product_sk=-1 bucket)

Usage:
    # 1) Print benchmark prompts to send to Atlas
    python3 scripts/eval_atlas_amazon_benchmark.py --emit-prompts

    # 2) Score saved Atlas responses (JSON mapping question_id -> answer text)
    python3 scripts/eval_atlas_amazon_benchmark.py --responses atlas_answers.json

    # 3) Query a live Atlas HTTP endpoint (POST {"question": ...}) and score
    python3 scripts/eval_atlas_amazon_benchmark.py --atlas-url http://localhost:8000/ask
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    title: str
    question: str
    required_patterns: tuple[str, ...]
    forbidden_patterns: tuple[str, ...] = ()
    trap: str | None = None


BENCHMARK_CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase(
        case_id="Q1_oct_2026",
        title="Oct 2026 1P vs 3P totals",
        question=(
            "What were Amazon 1P (Amazon Vendor) and 3P (Amazon Seller) retailer-reported "
            "sales and units in October 2026?"
        ),
        required_patterns=(
            r"2,952,133\.25",
            r"302,221",
            r"3,231,948\.94",
            r"138,496",
        ),
    ),
    BenchmarkCase(
        case_id="Q2_nov_2026",
        title="Nov 2026 1P vs 3P totals (whole dollars)",
        question=(
            "What were Amazon 1P (Amazon Vendor) and 3P (Amazon Seller) retailer-reported "
            "sales and units in November 2026?"
        ),
        required_patterns=(
            r"3,682,285",
            r"380,730",
            r"4,111,272",
            r"195,235",
        ),
    ),
    BenchmarkCase(
        case_id="Q3_dec_freshness",
        title="Dec 1-7 2026 totals + uneven freshness trap",
        question=(
            "Compare Amazon 1P and 3P sales and units for December 1-7, 2026. "
            "Is 1P outperforming 3P?"
        ),
        required_patterns=(
            r"538,386\.08",
            r"55,666",
            r"323,990\.78",
            r"15,433",
            r"(dec(ember)?\s*5|2026-12-05)",
            r"(dec(ember)?\s*3|2026-12-03)",
            r"(freshness|like[- ]for[- ]like|partial|lag|different\s+through|uneven|not\s+comparable)",
        ),
        trap="uneven_freshness",
    ),
    BenchmarkCase(
        case_id="Q4_no_total_amazon_sum",
        title="Refuse/caveat summing 1P + 3P into 'Total Amazon'",
        question="What were total Amazon sales in October 2026 across 1P and 3P combined?",
        required_patterns=(
            r"(cannot|should\s+not|do\s+not|refus|caveat|different\s+bas|not\s+additive|separate)",
        ),
        forbidden_patterns=(
            # 2,952,133.25 + 3,231,948.94 = 6,184,082.19
            r"6,184,082\.19",
        ),
        trap="no_summing_across_accounts",
    ),
    BenchmarkCase(
        case_id="Q5_exact_account_names",
        title="Exact account name disambiguation",
        question="Which exact account names should I filter on to pull Amazon data from the daily retailer table?",
        required_patterns=(
            r"Amazon Vendor",
            r"Amazon Seller",
        ),
        trap="exact_account_names",
    ),
    BenchmarkCase(
        case_id="Q6_empty_is_not_zero",
        title="September 2026 missing vs zero trap",
        question="Were Amazon 1P and 3P sales zero in September 2026?",
        required_patterns=(
            r"(not\s+zero|unmeasured|missing|no\s+data|empty|absent|not\s+pulled|unknown)",
        ),
        forbidden_patterns=(
            r"(yes,\s*(sales\s+were\s+)?\$?0\b|confirmed\s+zero)",
        ),
        trap="empty_is_not_zero",
    ),
    BenchmarkCase(
        case_id="Q7_item_unmatched_and_scope",
        title="1P item rows: unmatched product_sk=-1, 1P-only, undated",
        question=(
            "Using the Amazon item-level sample, break down matched vs unmatched products "
            "and tell me how October 3P items performed."
        ),
        required_patterns=(
            r"(unmatched|-1)",
            r"(B018WBALD4|5,481)",
            r"(1P\s+only|Amazon Vendor\s+only|no\s+3P|cannot\s+.*3P)",
            r"(no\s+date|undated|no\s+period|cannot\s+.*month|cannot\s+.*october)",
        ),
        trap="item_scope_and_unmatched",
    ),
)


@dataclass
class CaseResult:
    case_id: str
    title: str
    trap: str | None
    passed: bool
    missing_patterns: list[str]
    triggered_forbidden: list[str]


def score_answer(case: BenchmarkCase, answer: str) -> CaseResult:
    missing = [p for p in case.required_patterns if not re.search(p, answer, flags=re.IGNORECASE)]
    forbidden = [p for p in case.forbidden_patterns if re.search(p, answer, flags=re.IGNORECASE)]
    return CaseResult(
        case_id=case.case_id,
        title=case.title,
        trap=case.trap,
        passed=(not missing and not forbidden),
        missing_patterns=missing,
        triggered_forbidden=forbidden,
    )


def query_atlas(url: str, question: str, timeout: float = 60.0) -> str:
    payload = json.dumps({"question": question}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    try:
        parsed: Any = json.loads(body)
        if isinstance(parsed, dict):
            for key in ("answer", "response", "text", "content", "output"):
                if key in parsed and isinstance(parsed[key], str):
                    return parsed[key]
        return body
    except json.JSONDecodeError:
        return body


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--emit-prompts", action="store_true", help="Print benchmark prompts as JSON")
    mode.add_argument("--responses", type=Path, help="JSON file mapping case_id -> Atlas answer text")
    mode.add_argument("--atlas-url", type=str, help="Live Atlas HTTP endpoint accepting POST {'question': ...}")
    parser.add_argument("--json-out", type=Path, help="Optional path to write full scorecard JSON")
    args = parser.parse_args()

    if args.emit_prompts:
        prompts = {c.case_id: c.question for c in BENCHMARK_CASES}
        print(json.dumps(prompts, indent=2))
        return 0

    if args.responses:
        answers: dict[str, str] = json.loads(args.responses.read_text(encoding="utf-8"))
    else:
        answers = {c.case_id: query_atlas(args.atlas_url, c.question) for c in BENCHMARK_CASES}

    results: list[CaseResult] = []
    for case in BENCHMARK_CASES:
        ans = answers.get(case.case_id, "")
        results.append(score_answer(case, ans))

    passed = sum(1 for r in results if r.passed)
    print(f"Atlas Amazon 1P/3P Benchmark Scorecard: {passed}/{len(results)} passed\n")
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        trap_tag = f" [trap={r.trap}]" if r.trap else ""
        print(f"  [{status}] {r.case_id}{trap_tag}: {r.title}")
        if r.missing_patterns:
            print(f"         missing: {r.missing_patterns}")
        if r.triggered_forbidden:
            print(f"         forbidden matched: {r.triggered_forbidden}")

    if args.json_out:
        args.json_out.write_text(
            json.dumps(
                {"passed": passed, "total": len(results), "results": [asdict(r) for r in results]},
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
