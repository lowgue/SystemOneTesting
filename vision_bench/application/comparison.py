"""Compare answers and logprobs across two completed benchmark runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..infrastructure.storage import read_jsonl


def read_rows(run_dir: Path) -> dict[tuple[Any, ...], dict[str, Any]]:
    """Index prediction rows by repetition block, model, item ID, and domain."""
    rows: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in read_jsonl(run_dir / "predictions.jsonl"):
        key = (
            row.get("block"),
            row.get("model"),
            row.get("id"),
            row.get("domain"),
        )
        rows[key] = row
    return rows


def logprobs_for(row: dict[str, Any]) -> dict[str, float]:
    """Read numeric logprobs from protocol metrics or the raw response."""
    metrics = row.get("protocol_metrics", {})
    values = metrics.get("logprobs", {}) if isinstance(metrics, dict) else {}
    if isinstance(values, dict) and values:
        return {str(key): float(value) for key, value in values.items()}

    collected: dict[str, float] = {}
    answers = row.get("raw", {}).get("answers", {})
    if isinstance(answers, dict):
        for key, answer in answers.items():
            if not isinstance(answer, dict):
                continue
            for field in ("logprob", "log_probability", "score"):
                candidate = answer.get(field)
                if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
                    collected[str(key)] = float(candidate)
                    break
    return collected


def compare_runs(
    baseline: dict[tuple[Any, ...], dict[str, Any]],
    candidate: dict[tuple[Any, ...], dict[str, Any]],
    tolerance: float,
) -> dict[str, Any]:
    """Compare choices and logprobs for the image keys present in both runs."""
    common = sorted(set(baseline) & set(candidate), key=str)
    answer_mismatches: list[dict[str, Any]] = []
    logprob_mismatches: list[dict[str, Any]] = []
    missing_logprobs: list[dict[str, Any]] = []
    max_delta = 0.0

    for key in common:
        expected_row = baseline[key]
        actual_row = candidate[key]
        expected_answers = expected_row.get("predicted", {})
        actual_answers = actual_row.get("predicted", {})
        if expected_answers != actual_answers:
            answer_mismatches.append(
                dict(key=list(key), baseline=expected_answers, candidate=actual_answers)
            )

        expected_logprobs = logprobs_for(expected_row)
        actual_logprobs = logprobs_for(actual_row)
        if not expected_logprobs or not actual_logprobs:
            missing_logprobs.append(dict(key=list(key)))
            continue
        for field in sorted(set(expected_logprobs) & set(actual_logprobs)):
            delta = abs(expected_logprobs[field] - actual_logprobs[field])
            max_delta = max(max_delta, delta)
            if delta > tolerance:
                logprob_mismatches.append(
                    dict(
                        key=list(key),
                        field=field,
                        baseline=expected_logprobs[field],
                        candidate=actual_logprobs[field],
                        delta=delta,
                    )
                )

    ok = not answer_mismatches and not logprob_mismatches and not missing_logprobs
    return dict(
        compared=len(common),
        only_in_baseline=len(set(baseline) - set(candidate)),
        only_in_candidate=len(set(candidate) - set(baseline)),
        answer_mismatches=answer_mismatches,
        logprob_mismatches=logprob_mismatches,
        missing_logprobs=missing_logprobs,
        max_logprob_delta=max_delta,
        tolerance=tolerance,
        ok=ok,
    )
