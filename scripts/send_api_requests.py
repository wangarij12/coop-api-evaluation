
import requests
import json
import os
from dotenv import load_dotenv

load_dotenv()

API_ENDPOINT = os.getenv("API_ENDPOINT")
TARGET_MODEL = "co-opbank-loan-qa:latest"


def load_evalset():

    with open("data/evalset.json", "r") as file:
        return json.load(file)


def send_api_request(customer_enquiry):

    headers = {
        "Content-Type": "application/json"
    }

    payload = {
        "model": TARGET_MODEL,
        "messages": [
            {
                "role": "user",
                "content": customer_enquiry
            }
        ],
        "stream": False,
        "think": False
    }

    response = requests.post(
        API_ENDPOINT,
        headers=headers,
        json=payload,
        timeout=60
    )

    response.raise_for_status()

    return response.json()


def run_evalset():

    evalset = load_evalset()

    captured_responses = []

    for index, test_case in enumerate(evalset, start=1):

        prompt = test_case["input"]
        expected_output = test_case["expected_output"]

        print(f"\nRunning test case {index}")
        print(f"Prompt: {prompt}")

        try:

            api_response = send_api_request(prompt)

            actual_output = api_response["message"]["content"]

            captured_responses.append({
                "test_case_id": f"TC{index:03}",
                "input": prompt,
                "expected_output": expected_output,
                "actual_output": actual_output,
                "status": "SUCCESS"
            })

            print(f"Actual output: {actual_output}")

        except Exception as error:

            captured_responses.append({
                "test_case_id": f"TC{index:03}",
                "input": prompt,
                "expected_output": expected_output,
                "actual_output": None,
                "status": "FAILED",
                "error": str(error)
            })

            print(f"Request failed: {error}")

    # Save captured responses

    os.makedirs("results", exist_ok=True)

    with open("results/captured_responses.json", "w") as file:

        json.dump(
            captured_responses,
            file,
            indent=4
        )

    print("\nEvaluation prompts completed.")
    print(f"Total prompts: {len(evalset)}")
    print(f"Successful: {sum(r['status'] == 'SUCCESS' for r in captured_responses)}")
    print(f"Failed: {sum(r['status'] == 'FAILED' for r in captured_responses)}")


if __name__ == "__main__":
    run_evalset()
