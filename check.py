#!/usr/bin/env python3
"""Offline test runner for MetricMind AI.

Uses only the Python standard library and the local model through bot.reply().
Run from the project directory with: python3 check.py
Useful options:
    python3 check.py --limit 5       Run the first five test cases.
    python3 check.py --case 12       Run one CSV test case (1-based row number).
    python3 check.py --tolerance 0.01  Set numeric relative tolerance (default 1%).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from bot import reply

VALID_TYPES = {"answer", "clarify", "refuse"}
REQUIRED_COLUMNS = ["message", "type", "value"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MetricMind AI tests using the local Ollama model."
    )
    parser.add_argument(
        "--csv",
        default="questions.csv",
        help="Path to the test CSV file (default: questions.csv).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N test cases.",
    )
    parser.add_argument(
        "--case",
        type=int,
        default=None,
        help="Run one test case by its 1-based CSV row number.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.01,
        help="Relative numeric tolerance (default: 0.01 = 1%%).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Print only failures and the final summary.",
    )
    parser.add_argument(
        "--show-output",
        action="store_true",
        help="Show the bot's actual response for every test case.",
    )
    return parser.parse_args()


def load_cases(csv_path: Path) -> List[Dict[str, str]]:
    if not csv_path.is_file():
        raise FileNotFoundError("CSV file not found: {}".format(csv_path))

    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != REQUIRED_COLUMNS:
            raise ValueError(
                "CSV columns must be exactly: {}. Found: {}".format(
                    ", ".join(REQUIRED_COLUMNS), reader.fieldnames
                )
            )

        cases: List[Dict[str, str]] = []
        for line_number, row in enumerate(reader, start=2):
            message = (row.get("message") or "").strip()
            expected_type = (row.get("type") or "").strip().lower()
            expected_value = (row.get("value") or "").strip()

            if not message:
                raise ValueError("Empty message at CSV line {}.".format(line_number))
            if expected_type not in VALID_TYPES:
                raise ValueError(
                    "Invalid expected type {!r} at CSV line {}.".format(
                        expected_type, line_number
                    )
                )
            if expected_value:
                try:
                    parsed_value = float(expected_value)
                except ValueError as error:
                    raise ValueError(
                        "Non-numeric expected value at CSV line {}.".format(line_number)
                    ) from error
                if not math.isfinite(parsed_value):
                    raise ValueError(
                        "Expected value must be finite at CSV line {}.".format(line_number)
                    )
                if expected_type != "answer":
                    raise ValueError(
                        "Only answer rows may contain a numeric value (CSV line {}).".format(
                            line_number
                        )
                    )

            cases.append({
                "message": message,
                "type": expected_type,
                "value": expected_value,
            })

    if not cases:
        raise ValueError("The CSV contains no test cases.")
    return cases


def check_response(
    result: Any,
    expected_type: str,
    expected_value: str,
    tolerance: float,
) -> Tuple[bool, str]:
    if not isinstance(result, dict):
        return False, "reply() did not return a dictionary."

    for key in ("type", "value", "text"):
        if key not in result:
            return False, "reply() result is missing required key {!r}.".format(key)

    actual_type = result.get("type")
    if actual_type not in VALID_TYPES:
        return False, "Invalid response type: {!r}.".format(actual_type)
    if not isinstance(result.get("text"), str) or not result["text"].strip():
        return False, "Response text is missing or empty."
    if actual_type != expected_type:
        return False, "Expected type {!r}, received {!r}.".format(
            expected_type, actual_type
        )

    actual_value = result.get("value")
    if actual_value is not None:
        if isinstance(actual_value, bool) or not isinstance(actual_value, (int, float)):
            return False, "The response value must be a number or None."
        if not math.isfinite(float(actual_value)):
            return False, "The response value must be finite."

    if expected_type in ("clarify", "refuse"):
        if actual_value is not None:
            return False, "Clarify/refuse responses must have value=None."
        return True, "response type and structure match"

    if not expected_value:
        return True, "response type and structure match (no scalar value specified)"

    if isinstance(actual_value, bool) or actual_value is None:
        return False, "Expected numeric value {}, received {!r}.".format(
            expected_value, actual_value
        )

    try:
        expected_number = float(expected_value)
        actual_number = float(actual_value)
    except (TypeError, ValueError):
        return False, "Expected a numeric result; received {!r}.".format(actual_value)

    if not math.isfinite(actual_number):
        return False, "The returned numeric value is not finite."

    # The assignment accepts numeric answers within 1%; use relative tolerance.
    # A tiny absolute tolerance handles an expected value of exactly zero.
    if math.isclose(
        actual_number,
        expected_number,
        rel_tol=tolerance,
        abs_tol=1e-12,
    ):
        return True, "numeric value within {:.2%} tolerance".format(tolerance)

    difference = abs(actual_number - expected_number)
    allowed = max(abs(expected_number) * tolerance, 1e-12)
    return False, (
        "Expected {:.10g}, received {:.10g}; absolute difference {:.3g} "
        "exceeds allowed {:.3g}."
    ).format(expected_number, actual_number, difference, allowed)


def main() -> int:
    args = parse_args()

    if args.tolerance < 0 or not math.isfinite(args.tolerance):
        print("ERROR: tolerance must be a finite, non-negative number.", file=sys.stderr)
        return 2
    if args.limit is not None and args.limit < 1:
        print("ERROR: --limit must be at least 1.", file=sys.stderr)
        return 2
    if args.case is not None and args.case < 1:
        print("ERROR: --case uses a 1-based number and must be at least 1.", file=sys.stderr)
        return 2
    if args.case is not None and args.limit is not None:
        print("ERROR: use either --case or --limit, not both.", file=sys.stderr)
        return 2

    try:
        cases = load_cases(Path(args.csv))
    except (OSError, ValueError) as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        return 2

    total_in_file = len(cases)
    if args.case is not None:
        if args.case > total_in_file:
            print(
                "ERROR: --case {} is outside the CSV range (1-{}).".format(
                    args.case, total_in_file
                ),
                file=sys.stderr,
            )
            return 2
        selected = [(args.case, cases[args.case - 1])]
    else:
        selected = list(enumerate(cases, start=1))
        if args.limit is not None:
            selected = selected[:args.limit]

    print("MetricMind AI — Test Runner")
    print("CSV: {} | Selected: {} of {} | Numeric tolerance: {:.2%}".format(
        args.csv, len(selected), total_in_file, args.tolerance
    ))
    print("Note: each test is sent independently to the local Qwen model.\n")

    passed = 0
    failed = 0
    expected_counts: Counter[str] = Counter()
    passed_counts: Counter[str] = Counter()
    failures: List[Tuple[int, str, str]] = []

    for case_number, case in selected:
        expected_type = case["type"]
        expected_counts[expected_type] += 1

        result: Any = None
        try:
            result = reply(case["message"])
            is_ok, detail = check_response(
                result,
                expected_type,
                case["value"],
                args.tolerance,
            )
        except Exception as error:  # Keep the rest of the test run alive.
            is_ok = False
            detail = "reply() raised {}: {}".format(type(error).__name__, error)

        if is_ok:
            passed += 1
            passed_counts[expected_type] += 1
            if not args.quiet:
                print("PASS {:02d} [{}] {}".format(
                    case_number, expected_type.upper(), case["message"]
                ))

            if args.show_output and isinstance(result, dict):
                print("     Actual response:")
                print("     " + result["text"].replace("\\n", "\\n     "))
                print()
        else:
            failed += 1
            failures.append((case_number, case["message"], detail))
            print("FAIL {:02d} [{}] {}".format(
                case_number, expected_type.upper(), case["message"]
            ))
            print("     {}".format(detail))
            if isinstance(result, dict):
                response_text = result.get("text", "")
                if response_text:
                    print("     Actual response: {}".format(response_text[:700]))

    run_total = len(selected)
    percentage = (100.0 * passed / run_total) if run_total else 0.0

    print("\n" + "=" * 60)
    print("FINAL RESULT: {}/{} passed ({:.1f}%)".format(passed, run_total, percentage))
    print("Failed: {}".format(failed))
    print("\nBreakdown by expected response type:")
    for response_type in ("answer", "clarify", "refuse"):
        expected = expected_counts[response_type]
        successful = passed_counts[response_type]
        if expected:
            print("  {:7s}: {}/{} passed".format(response_type, successful, expected))

    if failures:
        print("\nFailure summary:")
        for case_number, message, detail in failures:
            print("  #{:02d} {} — {}".format(case_number, message, detail))
        print("\nReview these cases, improve the prompt or code where appropriate, and rerun.")
        return 1

    if run_total == total_in_file:
        print("\nAll CSV test cases passed.")
    else:
        print("\nPartial run completed. Run without --limit/--case for the full evaluation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
