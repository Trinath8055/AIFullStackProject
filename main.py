"""Workspace Run entry point: smoke-test the API without starting a server."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

KNOWN_TICKET_ID = "TKT-1001"
UNKNOWN_TICKET_ID = "TKT-9999"
SAMPLE_REQUESTS_PATH = Path(__file__).resolve().parent / "sample_requests.json"
EXPECTED_CATEGORIES = {"Account", "Billing", "General", "Technical"}


def main() -> None:
    """Exercise every route with TestClient and print actual results."""
    client = TestClient(app)

    health_response = client.get("/health")
    print(f"GET /health -> {health_response.status_code}")
    print(json.dumps(health_response.json(), indent=2))

    tickets_response = client.get("/tickets")
    tickets = tickets_response.json()
    print(f"GET /tickets -> {tickets_response.status_code} ({len(tickets)} tickets)")
    print(json.dumps(tickets[0], indent=2))

    detail_response = client.get(f"/tickets/{KNOWN_TICKET_ID}")
    print(f"GET /tickets/{KNOWN_TICKET_ID} -> {detail_response.status_code}")
    print(json.dumps(detail_response.json(), indent=2))

    missing_response = client.get(f"/tickets/{UNKNOWN_TICKET_ID}")
    print(f"GET /tickets/{UNKNOWN_TICKET_ID} -> {missing_response.status_code}")
    print(json.dumps(missing_response.json(), indent=2))

    preview_response = client.get("/tickets/preview")
    preview_tickets = preview_response.json()
    print(
        "GET /tickets/preview -> "
        f"{preview_response.status_code} ({len(preview_tickets)} records)"
    )
    print(json.dumps(preview_tickets[0], indent=2))

    alias_response = client.get("/t/preview")
    alias_tickets = alias_response.json()
    print(
        "GET /t/preview -> "
        f"{alias_response.status_code} ({len(alias_tickets)} records)"
    )

    samples = json.loads(SAMPLE_REQUESTS_PATH.read_text(encoding="utf-8"))
    if not isinstance(samples, list) or not samples:
        raise SystemExit("sample_requests.json must contain a non-empty list")

    prediction_statuses: list[int] = []
    for sample in samples:
        text = sample.get("text", "")
        scenario = sample.get("scenario", "sample")
        response = client.post("/predict", json={"text": text})
        print(f"POST /predict ({scenario}) -> {response.status_code}")
        print(json.dumps(response.json(), indent=2))
        prediction_statuses.append(response.status_code)

        if response.status_code == 200:
            body = response.json()
            if body["predicted_category"] not in EXPECTED_CATEGORIES:
                raise SystemExit(
                    f"Unexpected category: {body['predicted_category']}"
                )
            if (
                scenario in EXPECTED_CATEGORIES
                and body["predicted_category"] != scenario
            ):
                raise SystemExit(
                    f"Sample {scenario!r} predicted "
                    f"{body['predicted_category']!r}"
                )
            confidence = body["confidence"]
            if confidence is not None and not 0.0 <= confidence <= 1.0:
                raise SystemExit(f"Confidence outside [0, 1]: {confidence}")
            probabilities = body["class_probabilities"]
            if probabilities is not None:
                if not all(0.0 <= score <= 1.0 for score in probabilities.values()):
                    raise SystemExit("A class probability is outside [0, 1]")
                if abs(sum(probabilities.values()) - 1.0) > 1e-6:
                    raise SystemExit("Class probabilities do not sum to 1")

    if 503 in prediction_statuses:
        raise SystemExit(
            "Prediction artifacts are missing. Run `uv run python train_model.py` first."
        )

    blank_response = client.post("/predict", json={"text": "   "})
    print(f"POST /predict (blank) -> {blank_response.status_code}")
    print(json.dumps(blank_response.json(), indent=2))

    status_codes = [
        health_response.status_code,
        tickets_response.status_code,
        detail_response.status_code,
        missing_response.status_code,
        preview_response.status_code,
        alias_response.status_code,
        *prediction_statuses,
        blank_response.status_code,
    ]
    expected_codes = [200, 200, 200, 404, 200, 200] + [
        200
    ] * len(prediction_statuses) + [422]
    if status_codes != expected_codes:
        raise SystemExit(f"Smoke checks failed with status codes {status_codes}")
    if alias_tickets != preview_tickets:
        raise SystemExit("Preview alias returned different data")

    print("Smoke checks passed.")


if __name__ == "__main__":
    main()
