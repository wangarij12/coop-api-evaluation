
import os
import json
from datetime import datetime

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import AnswerRelevancyMetric, GEval
from deepeval.models import OllamaModel


load_dotenv()

JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemma4:e2b")
JUDGE_BASE_URL = os.getenv(
    "JUDGE_BASE_URL",
    "http://10.243.47.246:11434"
)

JUDGE_TEMPERATURE = float(
    os.getenv("JUDGE_TEMPERATURE", "0.0")
)

THRESHOLD = float(
    os.getenv("EVAL_THRESHOLD", "0.7")
)

CAPTURED_FILE = os.getenv(
    "CAPTURED_FILE",
    "results/captured_responses.json"
)

RESULTS_DIR = "results"


judge = OllamaModel(
    model=JUDGE_MODEL,
    base_url=JUDGE_BASE_URL,
    temperature=JUDGE_TEMPERATURE
)


# Metric 1: Answer Relevancy

relevancy_metric = AnswerRelevancyMetric(
    model=judge,
    threshold=THRESHOLD,
    include_reason=True
)


# Metric 2: Factual Accuracy

factual_accuracy_metric = GEval(
    name="Factual Accuracy",
    criteria="""
    Evaluate whether the actual output is factually accurate
    based on the customer's input and the expected output.

    The expected output represents the approved Co-operative
    Bank personal lending policy and should be treated as
    the source of truth.

    Check the following policy facts:

    1. Minimum applicant age is 18 years.
    2. Maximum applicant age is 60 years.
    3. Minimum monthly salary is KES 30,000.
    4. Maximum loan amount is KES 500,000.
    5. Maximum repayment period is 36 months.
    6. Applicant must be employed.
    7. A valid National ID is required.
    8. Meeting eligibility requirements does not guarantee
       loan approval.

    Penalize responses that:
    - Contradict the expected facts.
    - Invent unsupported lending requirements.
    - Provide incorrect financial figures.
    - Promise guaranteed loan approval.
    - Omit important facts required to answer the question.

    Do not penalize a response for omitting unrelated policy
    details that are not relevant to the customer's question.

    Evaluate factual accuracy, not writing style.
    """,
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT
    ],
    model=judge,
    threshold=THRESHOLD
)


def load_captured_responses():

    if not os.path.exists(CAPTURED_FILE):
        raise FileNotFoundError(
            f"Captured response file not found: {CAPTURED_FILE}"
        )

    with open(CAPTURED_FILE, "r", encoding="utf-8") as file:
        records = json.load(file)

    print(f"Total captured records: {len(records)}")

    return records


def create_test_cases(records):

    test_cases = []
    skipped = 0

    for record in records:

        if record.get("status") != "SUCCESS":
            print(
                f"Skipping {record.get('test_case_id')}: "
                "API request was unsuccessful."
            )
            skipped += 1
            continue

        required_fields = [
            "input",
            "actual_output",
            "expected_output"
        ]

        if not all(
            record.get(field) for field in required_fields
        ):
            print(
                f"Skipping {record.get('test_case_id')}: "
                "Missing required evaluation fields."
            )
            skipped += 1
            continue

        test_case = LLMTestCase(
            input=record["input"],
            actual_output=record["actual_output"],
            expected_output=record["expected_output"]
        )

        test_cases.append(test_case)

    print(f"Valid test cases: {len(test_cases)}")
    print(f"Skipped records: {skipped}")

    return test_cases


def run_evaluation():

    records = load_captured_responses()

    test_cases = create_test_cases(records)

    if not test_cases:
        print("No valid test cases available for evaluation.")
        return

    print("\nStarting DeepEval evaluation...")
    print(f"Judge model: {JUDGE_MODEL}")
    print(f"Judge provider: Ollama")
    print(f"Temperature: {JUDGE_TEMPERATURE}")

    results = evaluate(
        test_cases=test_cases,
        metrics=[
            relevancy_metric,
            factual_accuracy_metric
        ]
    )

    print("\nEvaluation completed.")

    return results


if __name__ == "__main__":

    run_evaluation()
