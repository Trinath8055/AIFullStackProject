"""Tests for the Day 2 preprocessing pipeline."""

from pathlib import Path

import pandas as pd
import pytest

from preprocess import (
    ALLOWED_CHANNELS,
    ALLOWED_PRIORITIES,
    OUTPUT_COLUMNS,
    REQUIRED_COLUMNS,
    clean_and_engineer_features,
    load_raw_data,
    normalize_text,
    preprocess_file,
)


def make_frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Build a raw-shaped DataFrame from readable row dictionaries."""
    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


def valid_noisy_frame() -> pd.DataFrame:
    return make_frame(
        [
            {
                "ticket_id": " TKT-3001 ",
                "subject": "  LOGIN   FAILED!!!  ",
                "description": "User cannot   sign in after reset.  ",
                "priority": " HIGH ",
                "channel": " Email ",
                "category": " Authentication ",
            },
            {
                "ticket_id": "TKT-3002",
                "subject": None,
                "description": "Payment API returns Error 500.",
                "priority": "urgent",
                "channel": "fax",
                "category": "",
            },
            {
                "ticket_id": "TKT-3003",
                "subject": "   ",
                "description": None,
                "priority": None,
                "channel": None,
                "category": None,
            },
            {
                "ticket_id": "TKT-3004",
                "subject": "Urgent deployment failure",
                "description": "",
                "priority": None,
                "channel": None,
                "category": " Deployment ",
            },
            {
                "ticket_id": "TKT-3005",
                "subject": "Dashboard colors misaligned",
                "description": "Columns look uneven on wide screens.",
                "priority": "low",
                "channel": "chat",
                "category": "UI",
            },
        ]
    )


def test_valid_noisy_input_processes_successfully() -> None:
    processed = clean_and_engineer_features(valid_noisy_frame())

    assert list(processed.columns) == OUTPUT_COLUMNS
    assert processed["ticket_id"].tolist() == [
        "TKT-3001",
        "TKT-3002",
        "TKT-3004",
        "TKT-3005",
    ]
    assert processed.loc[0, "subject"] == "login failed"
    assert processed.loc[1, "priority"] == "medium"
    assert processed.loc[1, "channel"] == "portal"
    assert processed.loc[1, "category"] == "general"
    assert processed.loc[2, "model_text"] == "urgent deployment failure"
    assert processed.loc[3, "has_urgent_words"] == False  # noqa: E712


def test_missing_required_columns_raise_readable_error() -> None:
    frame = valid_noisy_frame().drop(columns=["channel", "category"])

    with pytest.raises(ValueError) as error:
        clean_and_engineer_features(frame)

    message = str(error.value)
    assert "Missing required column" in message
    assert "channel" in message
    assert "category" in message


def test_invalid_priorities_default_to_medium() -> None:
    frame = make_frame(
        [
            {
                "ticket_id": "TKT-3101",
                "subject": "Priority blank",
                "description": "Text",
                "priority": "",
                "channel": "email",
                "category": "billing",
            },
            {
                "ticket_id": "TKT-3102",
                "subject": "Priority whitespace",
                "description": "Text",
                "priority": "   ",
                "channel": "email",
                "category": "billing",
            },
            {
                "ticket_id": "TKT-3103",
                "subject": "Priority null",
                "description": "Text",
                "priority": None,
                "channel": "email",
                "category": "billing",
            },
            {
                "ticket_id": "TKT-3104",
                "subject": "Priority invalid",
                "description": "Text",
                "priority": "urgent",
                "channel": "email",
                "category": "billing",
            },
            {
                "ticket_id": "TKT-3105",
                "subject": "Priority valid",
                "description": "Text",
                "priority": " HIGH ",
                "channel": "email",
                "category": "billing",
            },
        ]
    )

    processed = clean_and_engineer_features(frame)

    assert processed["priority"].tolist() == [
        "medium",
        "medium",
        "medium",
        "medium",
        "high",
    ]
    assert set(processed["priority"]) <= ALLOWED_PRIORITIES


def test_invalid_channels_default_to_portal() -> None:
    frame = make_frame(
        [
            {
                "ticket_id": "TKT-3201",
                "subject": "Channel blank",
                "description": "Text",
                "priority": "low",
                "channel": "",
                "category": "billing",
            },
            {
                "ticket_id": "TKT-3202",
                "subject": "Channel whitespace",
                "description": "Text",
                "priority": "low",
                "channel": "   ",
                "category": "billing",
            },
            {
                "ticket_id": "TKT-3203",
                "subject": "Channel null",
                "description": "Text",
                "priority": "low",
                "channel": None,
                "category": "billing",
            },
            {
                "ticket_id": "TKT-3204",
                "subject": "Channel invalid",
                "description": "Text",
                "priority": "low",
                "channel": "phone",
                "category": "billing",
            },
            {
                "ticket_id": "TKT-3205",
                "subject": "Channel valid",
                "description": "Text",
                "priority": "low",
                "channel": " EMAIL ",
                "category": "billing",
            },
        ]
    )

    processed = clean_and_engineer_features(frame)

    assert processed["channel"].tolist() == [
        "portal",
        "portal",
        "portal",
        "portal",
        "email",
    ]
    assert set(processed["channel"]) <= ALLOWED_CHANNELS


def test_missing_categories_default_to_general() -> None:
    frame = make_frame(
        [
            {
                "ticket_id": "TKT-3301",
                "subject": "Category blank",
                "description": "Text",
                "priority": "low",
                "channel": "email",
                "category": "",
            },
            {
                "ticket_id": "TKT-3302",
                "subject": "Category whitespace",
                "description": "Text",
                "priority": "low",
                "channel": "email",
                "category": "   ",
            },
            {
                "ticket_id": "TKT-3303",
                "subject": "Category null",
                "description": "Text",
                "priority": "low",
                "channel": "email",
                "category": None,
            },
            {
                "ticket_id": "TKT-3304",
                "subject": "Category preserved",
                "description": "Text",
                "priority": "low",
                "channel": "email",
                "category": " Billing ",
            },
        ]
    )

    processed = clean_and_engineer_features(frame)

    assert processed["category"].tolist() == [
        "general",
        "general",
        "general",
        "billing",
    ]


def test_rows_with_both_text_fields_empty_are_dropped() -> None:
    frame = make_frame(
        [
            {
                "ticket_id": "TKT-3401",
                "subject": "",
                "description": "",
                "priority": "low",
                "channel": "email",
                "category": "billing",
            },
            {
                "ticket_id": "TKT-3402",
                "subject": "   ",
                "description": None,
                "priority": "low",
                "channel": "email",
                "category": "billing",
            },
            {
                "ticket_id": "TKT-3403",
                "subject": "!!!",
                "description": "  ???  ",
                "priority": "low",
                "channel": "email",
                "category": "billing",
            },
            {
                "ticket_id": "TKT-3404",
                "subject": "Retained",
                "description": "Has content",
                "priority": "low",
                "channel": "email",
                "category": "billing",
            },
        ]
    )

    processed = clean_and_engineer_features(frame)

    assert processed["ticket_id"].tolist() == ["TKT-3404"]
    assert processed["model_text"].tolist() == ["retained has content"]


def test_single_non_empty_text_field_is_retained() -> None:
    frame = make_frame(
        [
            {
                "ticket_id": "TKT-3501",
                "subject": "Only subject",
                "description": "",
                "priority": "low",
                "channel": "email",
                "category": "billing",
            },
            {
                "ticket_id": "TKT-3502",
                "subject": None,
                "description": "Only description",
                "priority": "low",
                "channel": "email",
                "category": "billing",
            },
        ]
    )

    processed = clean_and_engineer_features(frame)

    assert processed["ticket_id"].tolist() == ["TKT-3501", "TKT-3502"]
    assert processed["model_text"].tolist() == [
        "only subject",
        "only description",
    ]


def test_text_lowercasing_and_whitespace_normalization() -> None:
    assert normalize_text("  LOGIN   FAILED!!!  ") == "login failed"
    assert (
        normalize_text("Payment   API\treturns  Error 500.")
        == "payment api returns error 500"
    )
    assert normalize_text(None) == ""
    assert normalize_text(float("nan")) == ""
    assert normalize_text("None") == ""
    assert normalize_text("A  B   C") == "a b c"


def test_model_text_joins_cleaned_fields_correctly() -> None:
    frame = make_frame(
        [
            {
                "ticket_id": "TKT-3601",
                "subject": "Reset   Password",
                "description": "Link   is EXPIRED.",
                "priority": "high",
                "channel": "email",
                "category": "authentication",
            }
        ]
    )

    processed = clean_and_engineer_features(frame)

    assert processed.loc[0, "model_text"] == "reset password link is expired"


def test_text_length_and_word_count_are_correct() -> None:
    frame = make_frame(
        [
            {
                "ticket_id": "TKT-3701",
                "subject": "Alpha beta",
                "description": "Gamma delta epsilon",
                "priority": "medium",
                "channel": "chat",
                "category": "general",
            }
        ]
    )

    processed = clean_and_engineer_features(frame)
    model_text = processed.loc[0, "model_text"]

    assert model_text == "alpha beta gamma delta epsilon"
    assert processed.loc[0, "text_length"] == len(model_text)
    assert processed.loc[0, "word_count"] == 5
    assert pd.api.types.is_integer_dtype(processed["text_length"])
    assert pd.api.types.is_integer_dtype(processed["word_count"])


def test_urgent_keywords_are_detected() -> None:
    frame = make_frame(
        [
            {
                "ticket_id": f"TKT-38{index:02d}",
                "subject": subject,
                "description": "",
                "priority": "high",
                "channel": "email",
                "category": "general",
            }
            for index, subject in enumerate(
                [
                    "urgent request",
                    "do it asap",
                    "service is down",
                    "an error occurred",
                    "upload failed",
                    "billing issue",
                    "normal request",
                ],
                start=1,
            )
        ]
    )

    processed = clean_and_engineer_features(frame)

    assert processed["has_urgent_words"].tolist() == [
        True,
        True,
        True,
        True,
        True,
        True,
        False,
    ]
    assert pd.api.types.is_bool_dtype(processed["has_urgent_words"])


def test_whole_word_matching_avoids_substring_false_positives() -> None:
    frame = make_frame(
        [
            {
                "ticket_id": "TKT-3901",
                "subject": "Download errors and failure updates",
                "description": "Urgently review the asapish code.",
                "priority": "low",
                "channel": "email",
                "category": "general",
            }
        ]
    )

    processed = clean_and_engineer_features(frame)

    assert processed.loc[0, "has_urgent_words"] == False  # noqa: E712


def test_blank_and_duplicate_ticket_ids_raise_readable_errors() -> None:
    blank_frame = make_frame(
        [
            {
                "ticket_id": "   ",
                "subject": "Blank ID",
                "description": "Text",
                "priority": "low",
                "channel": "email",
                "category": "general",
            }
        ]
    )
    duplicate_frame = make_frame(
        [
            {
                "ticket_id": "TKT-3950",
                "subject": "First",
                "description": "Text",
                "priority": "low",
                "channel": "email",
                "category": "general",
            },
            {
                "ticket_id": " TKT-3950 ",
                "subject": "Second",
                "description": "Text",
                "priority": "low",
                "channel": "email",
                "category": "general",
            },
        ]
    )

    with pytest.raises(ValueError, match="Blank or null ticket_id"):
        clean_and_engineer_features(blank_frame)
    with pytest.raises(ValueError, match="Duplicate ticket_id"):
        clean_and_engineer_features(duplicate_frame)


def test_csv_export_has_exact_columns_and_no_index(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    input_path = tmp_path / "raw.csv"
    output_path = tmp_path / "processed.csv"
    make_frame(
        [
            {
                "ticket_id": "TKT-8001",
                "subject": "Export fails",
                "description": "Report export failed",
                "priority": "high",
                "channel": "email",
                "category": "billing",
            },
            {
                "ticket_id": "TKT-8002",
                "subject": "",
                "description": "",
                "priority": "",
                "channel": "",
                "category": "",
            },
            {
                "ticket_id": "TKT-8003",
                "subject": "UI glitch",
                "description": "",
                "priority": "low",
                "channel": "chat",
                "category": "ui",
            },
        ]
    ).to_csv(input_path, index=False)

    processed = preprocess_file(input_path, output_path)

    output = capsys.readouterr().out
    assert "Input rows: 3" in output
    assert "Dropped rows (both subject and description empty): 1" in output
    assert "Output rows: 2" in output
    assert str(output_path.resolve()) in output

    exported = pd.read_csv(output_path)
    assert list(exported.columns) == OUTPUT_COLUMNS
    assert len(exported) == len(processed) == 2
    with output_path.open(encoding="utf-8") as csv_file:
        header = csv_file.readline().strip()
    assert header == ",".join(OUTPUT_COLUMNS)
    assert "Unnamed: 0" not in exported.columns


def test_missing_column_error_identifies_input_file(tmp_path: Path) -> None:
    input_path = tmp_path / "bad_raw.csv"
    output_path = tmp_path / "processed.csv"
    pd.DataFrame(
        [
            {
                "ticket_id": "TKT-9001",
                "subject": "Missing description",
                "priority": "high",
                "channel": "email",
                "category": "billing",
            }
        ]
    ).to_csv(input_path, index=False)

    with pytest.raises(ValueError) as error:
        preprocess_file(input_path, output_path)

    message = str(error.value)
    assert "description" in message
    assert str(input_path) in message


def test_empty_raw_file_and_missing_file_raise_clear_errors(
    tmp_path: Path,
) -> None:
    empty_path = tmp_path / "empty.csv"
    empty_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        load_raw_data(empty_path)
    with pytest.raises(FileNotFoundError, match="not found"):
        load_raw_data(tmp_path / "missing.csv")
