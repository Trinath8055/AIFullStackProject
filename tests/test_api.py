"""Endpoint tests for the VJ Assist AI Day 1 API."""

import csv
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import ALLOWED_PRIORITIES, ALLOWED_STATUSES, app

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "tickets.csv"
EXPECTED_KEYS = {
    "ticket_id",
    "customer_name",
    "product",
    "issue_text",
    "priority",
    "category",
    "status",
    "created_at",
}
KNOWN_TICKET_ID = "TKT-1001"


def read_csv_rows() -> list[dict[str, str]]:
    """Read the source dataset independently of the application."""
    with DATA_PATH.open(newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_health_returns_success_and_ticket_count(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["total_tickets"] == len(read_csv_rows())
    assert set(body) == {"status", "message", "total_tickets"}


def test_list_tickets_returns_all_required_fields(client: TestClient) -> None:
    response = client.get("/tickets")

    assert response.status_code == 200
    tickets = response.json()
    assert isinstance(tickets, list)
    assert len(tickets) >= 25
    assert all(set(ticket) == EXPECTED_KEYS for ticket in tickets)


def test_known_ticket_returns_matching_record(client: TestClient) -> None:
    expected = next(
        row for row in read_csv_rows() if row["ticket_id"] == KNOWN_TICKET_ID
    )

    response = client.get(f"/tickets/{KNOWN_TICKET_ID}")

    assert response.status_code == 200
    assert response.json() == expected


def test_unknown_ticket_returns_404_with_detail(client: TestClient) -> None:
    response = client.get("/tickets/TKT-9999")

    assert response.status_code == 404
    assert "TKT-9999" in response.json()["detail"]


def test_ticket_ids_are_unique(client: TestClient) -> None:
    ticket_ids = [ticket["ticket_id"] for ticket in client.get("/tickets").json()]

    assert len(ticket_ids) == len(set(ticket_ids))


def test_ticket_values_use_documented_sets(client: TestClient) -> None:
    tickets = client.get("/tickets").json()

    assert {ticket["priority"] for ticket in tickets} <= ALLOWED_PRIORITIES
    assert {ticket["status"] for ticket in tickets} <= ALLOWED_STATUSES
