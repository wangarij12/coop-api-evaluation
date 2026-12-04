import json
import time

from send_api_requests import send_api_request


def capture_response(customer_enquiry):
    start_time = time.perf_counter()

    try:
        response = send_api_request(customer_enquiry)
        latency = time.perf_counter() - start_time

        return {
            "input": customer_enquiry,
            "actual_output": response["message"]["content"],
            "model": response.get("model"),
            "done": response.get("done"),
            "latency_seconds": round(latency, 3),
            "status": "SUCCESS"
        }
    except Exception as error:
        return {
            "input": customer_enquiry,
            "actual_output": None,
            "status": "FAILED",
            "error": str(error)
        }


if __name__ == "__main__":
    enquiry = "What are the eligibility requirements for a personal loan?"
    result = capture_response(enquiry)
    print(json.dumps(result, indent=4))
