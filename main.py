"""Workspace Run entry point: smoke-test the API without starting a server."""

import json

from fastapi.testclient import TestClient

from app.main import app

KNOWN_TICKET_ID = "TKT-1001"
UNKNOWN_TICKET_ID = "TKT-9999"


def main() -> None:
    """Exercise the required endpoints with TestClient and print results."""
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

    status_codes = [
        health_response.status_code,
        tickets_response.status_code,
        detail_response.status_code,
        missing_response.status_code,
        preview_response.status_code,
        alias_response.status_code,
    ]
    if status_codes != [200, 200, 200, 404, 200, 200]:
        raise SystemExit(f"Smoke checks failed with status codes {status_codes}")
    if alias_tickets != preview_tickets:
        raise SystemExit("Preview alias returned different data")

    print("Smoke checks passed.")


if __name__ == "__main__":
    main()
