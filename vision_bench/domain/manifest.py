"""Pure manifest structure and label validation rules."""

from __future__ import annotations

from typing import Any


def validate_annotations(item: dict[str, Any], domain: dict[str, Any]) -> None:
    """Validate optional partial annotations against a domain's allowed fields."""
    annotations = item.get("annotations")
    if annotations is None:
        return
    fields = domain["questions"]
    if (
        not isinstance(annotations, dict)
        or not annotations
        or not set(annotations) <= set(fields)
    ):
        raise ValueError(f"Invalid annotation fields: {item['id']}")
    if any(
        value not in fields[key]["criteria"]
        for key, value in annotations.items()
    ):
        raise ValueError(f"Invalid annotation label: {item['id']}")


def validate_expected(
    item: dict[str, Any], domain: dict[str, Any], allow_partial: bool = False
) -> None:
    """Validate expected labels, allowing subsets for question-plan contracts."""
    expected = item.get("expected")
    if expected is None:
        return
    questions = domain["questions"]
    if allow_partial:
        invalid_fields = set(expected) - set(questions)
        if invalid_fields:
            raise ValueError(f"Unknown expected fields: {item['id']}")
    elif set(expected) != set(questions):
        raise ValueError(f"Incomplete expected fields: {item['id']}")
    if any(
        value not in questions[key]["criteria"]
        for key, value in expected.items()
    ):
        raise ValueError(f"Invalid expected label: {item['id']}")


def validate_manifest_structure(
    document: dict[str, Any], contract: dict[str, Any]
) -> list[dict[str, Any]]:
    """Validate manifest item uniqueness, domain membership, and labels."""
    items = document.get("items", [])
    if not items:
        raise ValueError("Manifest has no items")

    seen_ids: set[str] = set()
    for item in items:
        if item["id"] in seen_ids:
            raise ValueError(f"Duplicate event ID: {item['id']}")
        seen_ids.add(item["id"])

        domain = contract["domains"].get(item["domain"])
        if domain is None:
            raise ValueError(f"Unsupported domain: {item['domain']}")

        validate_annotations(item, domain)
        validate_expected(item, domain, bool(contract.get("question_plans")))
    return items
