"""Workspace Run entry point: smoke-test the Day 1-7 API without a server."""

import json
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

import config
import feedback_log
import model_registry
import retraining
import review_queue
from app.main import app

KNOWN_TICKET_ID = "TKT-1001"
UNKNOWN_TICKET_ID = "TKT-9999"
SAMPLE_REQUESTS_PATH = Path(__file__).resolve().parent / "sample_requests.json"
DASHBOARD_EVIDENCE_PATH = (
    Path(__file__).resolve().parent / "reports" / "dashboard_preview.html"
)
EXPECTED_CATEGORIES = {"Account", "Billing", "General", "Technical"}


def check_predictions(
    client: TestClient,
    endpoint: str,
    samples: list[dict[str, str]],
    train_command: str,
    check_explanation: bool = False,
) -> list[int]:
    """Exercise one prediction endpoint and validate every response."""
    statuses: list[int] = []

    for sample in samples:
        text = sample.get("text", "")
        scenario = sample.get("scenario", "sample")
        response = client.post(endpoint, json={"text": text})
        print(f"POST {endpoint} ({scenario}) -> {response.status_code}")
        print(json.dumps(response.json(), indent=2))
        statuses.append(response.status_code)

        if response.status_code != 200:
            continue

        body = response.json()
        if body["predicted_category"] not in EXPECTED_CATEGORIES:
            raise SystemExit(f"Unexpected category: {body['predicted_category']}")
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

        if check_explanation:
            top_features = body.get("top_features")
            if not isinstance(top_features, list):
                raise SystemExit("Logistic response is missing top_features")
            if len(top_features) > 5:
                raise SystemExit("Explanation returned more than five features")
            for feature in top_features:
                if set(feature) != {"token", "importance"}:
                    raise SystemExit(f"Malformed explanation feature: {feature}")
                if float(feature["importance"]) <= 0:
                    raise SystemExit("Explanation importance must be positive")
            if body.get("review_required") is not body.get("manual_review"):
                raise SystemExit("review_required and manual_review disagree")
            expected_review = confidence < config.REVIEW_THRESHOLD
            if body.get("review_required") is not expected_review:
                raise SystemExit("review_required does not match the threshold")

    if 503 in statuses:
        raise SystemExit(
            f"Prediction artifacts are missing. Run `{train_command}` first."
        )

    return statuses


def main() -> None:
    """Exercise every Day 1-7 route with TestClient and print actual results."""
    # Keep the smoke run from changing real queue, feedback, registry, model,
    # report, or metadata evidence while still exercising every side effect.
    smoke_temp = tempfile.TemporaryDirectory(prefix="vj-assist-smoke-")
    smoke_dir = Path(smoke_temp.name)
    real_feedback_path = feedback_log.FEEDBACK_LOG_PATH
    review_queue.QUEUE_PATH = smoke_dir / "review_queue.json"
    feedback_log.FEEDBACK_LOG_PATH = smoke_dir / "feedback.jsonl"
    model_registry.REGISTRY_PATH = smoke_dir / "model_registry.json"
    retraining.QUEUE_PATH = smoke_dir / "review_queue.json"
    retraining.REGISTRY_PATH = smoke_dir / "model_registry.json"
    retraining.MODELS_DIR = smoke_dir / "models"
    retraining.REPORTS_DIR = smoke_dir / "reports"
    config.MODEL_METADATA_PATH = smoke_dir / "model_metadata.json"
    print(f"Smoke-test state isolated at: {smoke_dir}")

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

    day3_statuses = check_predictions(
        client,
        "/predict",
        samples,
        "uv run python train_model.py",
    )
    day4_statuses = check_predictions(
        client,
        "/predict/logistic",
        samples,
        "uv run python train.py",
        check_explanation=True,
    )

    queue_response = client.get("/review-queue")
    queue_records = queue_response.json()
    print(
        "GET /review-queue -> "
        f"{queue_response.status_code} ({len(queue_records)} records)"
    )
    if queue_response.status_code == 200:
        if not all(record.get("status") == "pending" for record in queue_records):
            raise SystemExit("Day 6 queue contains a record that is not pending")
        if not all(
            record.get("source") == "low_confidence_prediction"
            for record in queue_records
        ):
            raise SystemExit("Day 6 queue contains an unexpected source")
        print(json.dumps(queue_records[:1], indent=2))

    versions_response = client.get("/models/versions")
    print(f"GET /models/versions -> {versions_response.status_code}")
    if versions_response.status_code == 200:
        versions_body = versions_response.json()
        print(json.dumps(versions_body, indent=2))
        if not versions_body.get("active_version_id"):
            raise SystemExit("Day 6 registry has no active version")

    analysis_response = client.get("/analysis/summary")
    print(f"GET /analysis/summary -> {analysis_response.status_code}")
    print(json.dumps(analysis_response.json(), indent=2))
    if analysis_response.status_code == 200:
        analysis_body = analysis_response.json()
        if not 0.0 <= analysis_body["review_threshold"] <= 1.0:
            raise SystemExit("Analysis returned an invalid review threshold")
        if analysis_body["low_confidence_count"] > analysis_body[
            "total_validation_samples"
        ]:
            raise SystemExit("Low-confidence count exceeds validation samples")

    # The dashboard is read-only, so render it from the real feedback evidence
    # while every write remains isolated in the temporary directory.
    feedback_log.FEEDBACK_LOG_PATH = real_feedback_path
    try:
        dashboard_response = client.get("/dashboard")
    finally:
        feedback_log.FEEDBACK_LOG_PATH = smoke_dir / "feedback.jsonl"
    print(
        "GET /dashboard -> "
        f"{dashboard_response.status_code} ({len(dashboard_response.text)} chars)"
    )
    if dashboard_response.status_code == 200:
        DASHBOARD_EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
        DASHBOARD_EVIDENCE_PATH.write_text(
            dashboard_response.text, encoding="utf-8"
        )
        print(f"Saved dashboard evidence: {DASHBOARD_EVIDENCE_PATH}")

    model_info_response = client.get("/model-info")
    print(f"GET /model-info -> {model_info_response.status_code}")
    print(json.dumps(model_info_response.json(), indent=2))
    if model_info_response.status_code == 200:
        model_info = model_info_response.json()
        if set(model_info["classes"]) != EXPECTED_CATEGORIES:
            raise SystemExit("Day 7 model-info returned unexpected classes")
        if not model_info["artifact_exists"]:
            raise SystemExit("Day 7 model-info reports a missing artifact")
        if not 0.0 <= model_info["confidence_threshold"] <= 1.0:
            raise SystemExit("Day 7 model-info returned an invalid threshold")
        if not 0.0 <= model_info["queue_threshold"] <= 1.0:
            raise SystemExit("Day 7 model-info returned an invalid queue threshold")

    batch_response = client.post(
        "/predict-batch",
        json={
            "tickets": [
                {
                    "ticket_id": "TKT-1001",
                    "text": "The invoice total is incorrect and I was charged twice.",
                },
                {
                    "ticket_id": "TKT-1002",
                    "text": "I cannot log in after a password reset.",
                },
            ]
        },
    )
    print(f"POST /predict-batch -> {batch_response.status_code}")
    if batch_response.status_code == 200:
        batch_body = batch_response.json()
        print(
            json.dumps(
                {
                    "total": batch_body["total"],
                    "review_required_count": batch_body[
                        "review_required_count"
                    ],
                    "queued_for_review_count": batch_body[
                        "queued_for_review_count"
                    ],
                },
                indent=2,
            )
        )
        if batch_body["total"] != 2 or len(batch_body["results"]) != 2:
            raise SystemExit("Day 7 batch response has the wrong size")
        for index, result in enumerate(batch_body["results"]):
            if result["index"] != index:
                raise SystemExit("Day 7 batch results are out of order")
            if result["predicted_category"] not in EXPECTED_CATEGORIES:
                raise SystemExit("Day 7 batch returned an unexpected category")
            if not 0.0 <= result["confidence"] <= 1.0:
                raise SystemExit("Day 7 batch returned an invalid confidence")

    retrain_validation_response = client.post(
        "/retrain", json={"action": "activate"}
    )
    print(
        "POST /retrain (unsupported action) -> "
        f"{retrain_validation_response.status_code} (no model trained)"
    )
    print(json.dumps(retrain_validation_response.json(), indent=2))
    if list(retraining.MODELS_DIR.glob("ticket_model_*")):
        raise SystemExit("Day 7 rejected retraining still wrote an artifact")

    feedback_response = client.post(
        "/feedback",
        json={
            "ticket_id": "TKT-1001",
            "ticket_text": "Smoke-test feedback stored only in the temp folder.",
            "predicted_label": "Technical",
            "confidence": 0.4,
            "corrected_label": "Billing",
            "reviewer_notes": "Smoke-test reviewer note.",
        },
    )
    print(f"POST /feedback (valid) -> {feedback_response.status_code}")
    if feedback_response.status_code == 201:
        feedback_record = feedback_response.json()["record"]
        if feedback_record["ticket_id"] != "TKT-1001":
            raise SystemExit("Day 7 feedback did not preserve the ticket ID")
        if not feedback_log.FEEDBACK_LOG_PATH.is_file():
            raise SystemExit("Day 7 feedback was not persisted")

    blank_response = client.post("/predict", json={"text": "   "})
    print(f"POST /predict (blank) -> {blank_response.status_code}")
    print(json.dumps(blank_response.json(), indent=2))

    blank_logistic_response = client.post("/predict/logistic", json={"text": "   "})
    print(f"POST /predict/logistic (blank) -> {blank_logistic_response.status_code}")
    print(json.dumps(blank_logistic_response.json(), indent=2))

    invalid_feedback_response = client.post(
        "/feedback",
        json={
            "ticket_text": "Smoke-test ticket (not stored)",
            "predicted_label": "Billing",
            "confidence": 1.5,
        },
    )
    print(
        "POST /feedback (invalid confidence) -> "
        f"{invalid_feedback_response.status_code} (not stored)"
    )
    print(json.dumps(invalid_feedback_response.json(), indent=2))

    status_codes = [
        health_response.status_code,
        tickets_response.status_code,
        detail_response.status_code,
        missing_response.status_code,
        preview_response.status_code,
        alias_response.status_code,
        *day3_statuses,
        *day4_statuses,
        queue_response.status_code,
        versions_response.status_code,
        analysis_response.status_code,
        dashboard_response.status_code,
        model_info_response.status_code,
        batch_response.status_code,
        retrain_validation_response.status_code,
        feedback_response.status_code,
        blank_response.status_code,
        blank_logistic_response.status_code,
        invalid_feedback_response.status_code,
    ]
    expected_codes = (
        [200, 200, 200, 404, 200, 200]
        + [200] * len(day3_statuses)
        + [200] * len(day4_statuses)
        + [200, 200, 200, 200]
        + [200, 200, 422, 201]
        + [422, 422, 422]
    )
    if status_codes != expected_codes:
        raise SystemExit(f"Smoke checks failed with status codes {status_codes}")
    if alias_tickets != preview_tickets:
        raise SystemExit("Preview alias returned different data")

    smoke_temp.cleanup()
    print("Smoke checks passed.")


if __name__ == "__main__":
    main()
