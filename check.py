import csv
import json
from pathlib import Path

from bot import print_self_test_results, run_self_tests


ROOT = Path(__file__).resolve().parent


def validate_release_questions():
    questions_path = ROOT / "questions" / "metricmind_question_bank_v1.csv"
    results_path = ROOT / "reports" / "final_100_question_results_release.csv"
    summary_path = ROOT / "reports" / "final_validation_summary_release.json"

    with questions_path.open("r", newline="", encoding="utf-8-sig") as file:
        questions = list(csv.DictReader(file))

    with results_path.open("r", newline="", encoding="utf-8-sig") as file:
        results = list(csv.DictReader(file))

    with summary_path.open("r", encoding="utf-8") as file:
        summary = json.load(file)

    question_by_id = {row["question_id"]: row for row in questions}
    result_by_id = {row["question_id"]: row for row in results}
    if len(question_by_id) != len(questions):
        raise ValueError("The release question bank contains duplicate IDs.")
    if len(result_by_id) != len(results):
        raise ValueError("The release results contain duplicate question IDs.")
    if question_by_id.keys() != result_by_id.keys():
        raise ValueError("The release question bank and results have different IDs.")

    matched = 0
    for question_id, question in question_by_id.items():
        result = result_by_id[question_id]
        if (
            result["question"] == question["question"]
            and result["expected_route"] == question["expected_route"]
            and result["actual_route"] == question["expected_route"]
            and result["route_match"].casefold() == "true"
            and result["status"] == "COMPLETED"
        ):
            matched += 1

    execution = summary["execution"]
    routing = summary["routing"]
    total = len(questions)
    valid = (
        total == summary["total_questions"]
        and execution["completed"] == total
        and execution["errors"] == 0
        and execution["empty"] == 0
        and execution["timeouts"] == 0
        and routing["policy_matches"] == matched == total
        and routing["policy_mismatches"] == 0
    )
    print(
        "V2 release questions: {}/{} completed and policy-matched".format(
            matched, total
        )
    )
    return valid


def main():
    results = run_self_tests()
    self_tests_passed = print_self_test_results(results)
    release_questions_passed = validate_release_questions()
    return 0 if self_tests_passed and release_questions_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
