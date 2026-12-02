"""Pure domain normalization and absence-gate finalization rules."""

from __future__ import annotations

import re
from typing import Any


def normalize_text(
    contract: dict[str, Any],
    domain: str,
    key: str,
    raw: Any,
) -> str:
    """Map a free-text model answer to one label in the configured taxonomy.

    Ambiguous, empty, or out-of-taxonomy answers become ``parse_error``. The
    returned label is not evidence that the model's visual claim is correct.
    """
    text = re.sub(r"[^a-z0-9]+", " ", str(raw).lower()).strip()
    if not text:
        return "parse_error"

    if text in {
        "unknown",
        "not visible",
        "unclear",
        "cannot tell",
        "not identifiable",
        "unidentifiable",
    }:
        return contract["absence"][domain] if key != "presence" else "parse_error"

    if key == "presence":
        if text in {"yes", "no"}:
            return text
        if re.match(r"^(no|not|there is no|there are no)\b", text):
            return "no"
        if re.match(r"^(yes|there is a|there are)\b", text):
            return "yes"
        return "parse_error"

    if key == "helmet" and re.match(r"^(no|not)\b", text):
        return "no"
    if key == "carrying" and re.match(r"^(no|not carrying|nothing|none)\b", text):
        return "none"

    choices = contract["domains"][domain]["questions"][key]["criteria"]

    def clean(value: str) -> str:
        """Normalize a candidate label before comparing it with the response."""
        return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()

    if key == "body" and "pickup" in choices and text in {"pickup", "pickup truck"}:
        return "pickup"

    aliases = {
        choice: [clean(choice), clean(label)]
        for choice, label in choices.items()
        if choice not in {"unknown", "not_visible"}
    }
    aliases.update(contract.get("aliases", {}).get(key, {}))

    def has_term(term: str) -> bool:
        """Check whether a normalized label appears as a complete phrase."""
        return f" {clean(term)} " in f" {text} "

    if key == "helmet" and (has_term("hard hat") or has_term("hardhat")):
        return "yes"

    hits = {
        choice
        for choice, terms in aliases.items()
        if any(has_term(term) for term in terms)
    }
    return next(iter(hits)) if len(hits) == 1 else "parse_error"


def finalize(
    contract: dict[str, Any],
    domain: str,
    answers: dict[str, Any],
) -> dict[str, Any]:
    """Validate model choices and apply the contract's absence rule.

    The result keeps both raw normalized choices and post-absence choices so
    reports can explain how the final description was formed.
    """
    fields = contract["domains"][domain]["questions"]
    predicted = {key: str(answers.get(key, "parse_error")) for key in fields}
    before_absence_gate = dict(predicted)

    if predicted.get("presence") == "no":
        predicted.update(
            {
                key: contract["absence"][domain]
                for key in predicted
                if key != "presence"
            }
        )

    valid = all(
        value in fields[key]["criteria"] for key, value in predicted.items()
    )
    facts = (
        {
            key: value
            for key, value in predicted.items()
            if key != "presence"
            and value not in {"unknown", "not_visible", "parse_error"}
        }
        if predicted.get("presence") == "yes"
        else {}
    )

    labels = [f"{key}={value}" for key, value in facts.items()]
    description = (
        ("Veículo" if domain == "vehicle" else "Pessoa")
        + (": " + ", ".join(labels) if labels else "")
        + "."
        if predicted.get("presence") == "yes"
        else None
    )
    return dict(
        predicted=predicted,
        before_absence_gate=before_absence_gate,
        valid=valid,
        description=description,
        facts=facts,
    )
