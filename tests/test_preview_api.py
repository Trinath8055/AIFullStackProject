"""Tests for the Day 2 ticket preview API routes."""

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app.main as main_module

EXPECTED_FIELDS = {
    "ticket_id",
    "subject",
    "description",
    "priority",
    "channel",
    "category",
    "model_text",
    "text_length",
    "word_count",
    "has_urgent_words",
}


@pytest.fixture
def client() -> TestClient:
    with TestClient(main_module.app) as test_client:
        yield test_client


@pytest.fixture
def processed_path(tmp_path: Path) -> Path:
    path = tmp_path / "processed_tickets.csv"
    rows = []
    for index in range(1, 13):
        subject = f"preview subject {index}"
        description = f"preview description {index}"
        model_text = f"{subject} {description}"
        rows.append(
            {
                "ticket_id": f"TKT-90{index:02d}",
                "subject": subject,
                "description": description,
                "priority": "high" if index % 2 else "medium",
                "channel": "email" if index % 2 else "portal",
                "category": "billing",
                "model_text": model_text,
                "text_length": len(model_text),
                "word_count": len(model_text.split()),
                "has_urgent_words": index % 2 == 0,
            }
        )
    pd.DataFrame(rows, columns=main_module.PREVIEW_COLUMNS).to_csv(
        path, index=False
    )
    return path


def test_preview_returns_at_most_ten_records_with_all_fields(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    processed_path: Path,
) -> None:
    monkeypatch.setattr(main_module, "PREVIEW_DATA_PATH", processed_path)

    response = client.get("/tickets/preview")

    assert response.status_code == 200
    records = response.json()
    assert isinstance(records, list)
    assert len(records) == 10
    assert all(set(record) == EXPECTED_FIELDS for record in records)
    assert records[0]["ticket_id"] == "TKT-9001"
    assert isinstance(records[0]["text_length"], int)
    assert isinstance(records[0]["word_count"], int)
    assert isinstance(records[0]["has_urgent_words"], bool)
    assert records[0]["text_length"] == len(records[0]["model_text"])
    assert records[0]["word_count"] == len(records[0]["model_text"].split())


def test_alias_returns_identical_data(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    processed_path: Path,
) -> None:
    monkeypatch.setattr(main_module, "PREVIEW_DATA_PATH", processed_path)

    canonical = client.get("/tickets/preview")
    alias = client.get("/t/preview")

    assert alias.status_code == 200
    assert alias.json() == canonical.json()


def test_missing_processed_file_returns_clear_404(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        main_module, "PREVIEW_DATA_PATH", tmp_path / "missing_processed.csv"
    )

    response = client.get("/tickets/preview")

    assert response.status_code == 404
    detail = response.json()["detail"]
    assert "Processed ticket data not found" in detail
    assert "preprocess.py" in detail


def test_valid_header_only_csv_returns_empty_list(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "header_only.csv"
    pd.DataFrame(columns=main_module.PREVIEW_COLUMNS).to_csv(path, index=False)
    monkeypatch.setattr(main_module, "PREVIEW_DATA_PATH", path)

    response = client.get("/tickets/preview")

    assert response.status_code == 200
    assert response.json() == []


def test_missing_processed_columns_returns_503(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "invalid_processed.csv"
    path.write_text("ticket_id,subject\nTKT-1,hello\n", encoding="utf-8")
    monkeypatch.setattr(main_module, "PREVIEW_DATA_PATH", path)

    response = client.get("/tickets/preview")

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "Processed ticket data is unavailable" in detail
    assert "missing columns" in detail.lower()
