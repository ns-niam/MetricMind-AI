import csv
import math
import sys
from pathlib import Path
from bot import reply


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("questions.csv")
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["message", "type", "value"]:
            raise ValueError("CSV headers must be message,type,value")
        cases = list(reader)
    if len(cases) < 20:
        raise ValueError("At least 20 test cases are required")
    expected_counts = {"answer": 0, "clarify": 0, "refuse": 0}
    passed_counts = {"answer": 0, "clarify": 0, "refuse": 0}
    failed = 0
    print("MetricMind AI — Test Runner")
    print("CSV: {} | Test cases: {} | Numeric tolerance: 1.00%\n".format(path, len(cases)))
    for number, case in enumerate(cases, 1):
        message = case["message"].strip()
        expected_type = case["type"].strip().lower()
        expected = case["value"].strip()
        expected_counts[expected_type] += 1
        try:
            actual = reply(message)
            ok = isinstance(actual, dict) and actual.get("type") == expected_type
            if ok and expected_type == "answer" and expected:
                value = actual.get("value")
                ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isclose(float(value), float(expected), rel_tol=0.01, abs_tol=1e-12)
            if ok and expected_type in ("clarify", "refuse"):
                ok = actual.get("value") is None
            detail = actual.get("text", "No response text") if isinstance(actual, dict) else str(actual)
        except Exception as error:
            ok = False
            detail = "{}: {}".format(type(error).__name__, error)
        status = "PASS" if ok else "FAIL"
        print("{} {:02d} [{}] {}".format(status, number, expected_type.upper(), message))
        for line in str(detail).splitlines():
            print("     {}".format(line))
        if ok:
            passed_counts[expected_type] += 1
        else:
            failed += 1
            print("     Expected type/value: {}/{}".format(expected_type, expected or "not specified"))
        print()
    passed = len(cases) - failed
    print("=" * 58)
    print("FINAL RESULT: {}/{} passed ({:.1f}%)".format(passed, len(cases), 100 * passed / len(cases)))
    print("Failed: {}".format(failed))
    for kind in ("answer", "clarify", "refuse"):
        print("{}: {}/{}".format(kind.title(), passed_counts[kind], expected_counts[kind]))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
