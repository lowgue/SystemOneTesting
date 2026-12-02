"""Contract rules, model configuration validation, and prompt/question protocols."""

from __future__ import annotations

from copy import deepcopy
import json
import re
from typing import Any, Iterable

KNOWN_ADAPTERS = frozenset(
    {"mock", "systemone_http", "vllm_openai", "blip", "laya", "d1_omni"}
)

PROFILES = {
    "blip": [
        {"id": "short_open", "name": "Pergunta curta aberta", "group": "baseline"},
        {"id": "short_options", "name": "Pergunta com alternativas", "group": "prompts"},
        {"id": "long_descriptions", "name": "Alternativas descritivas", "group": "prompts"},
        {"id": "structured_json", "name": "Solicitação de JSON", "group": "prompts"},
        {
            "id": "short_serial",
            "name": "Pergunta curta, uma inferência por atributo",
            "group": "requests",
        },
    ],
    "laya": [
        {
            "id": "native_short",
            "name": "Alternativas nativas curtas, request conjunto",
            "group": "baseline",
        },
        {
            "id": "native_descriptive",
            "name": "Alternativas nativas descritivas",
            "group": "prompts",
        },
        {
            "id": "native_serial",
            "name": "Alternativas curtas, um request por atributo",
            "group": "requests",
        },
    ],
    "systemone_http": [
        {"id": "native_short", "name": "Alternativas nativas curtas", "group": "baseline"},
        {"id": "native_descriptive", "name": "Alternativas nativas descritivas", "group": "prompts"},
    ],
    "vllm_openai": [
        {"id": "native_short", "name": "Alternativas nativas curtas", "group": "baseline"},
    ],
    "d1_omni": [
        {"id": "native_short", "name": "Alternativas nativas curtas", "group": "baseline"},
        {"id": "native_descriptive", "name": "Alternativas nativas descritivas", "group": "prompts"},
    ],
}

MODES = {"baseline", "prompts", "requests", "all"}

DESCRIPTIONS = {
    "black": "Black or deep dark tone",
    "white": "White or off-white bright tone",
    "gray_silver": "Gray or silver metallic tone",
    "red": "Red, crimson, or cherry tone",
    "blue": "Blue, navy, or sky blue tone",
    "green": "Green, forest, or lime tone",
    "yellow": "Yellow or bright golden tone",
    "orange": "Orange or amber tone",
    "brown": "Brown, bronze, or earth tone",
    "purple": "Purple or violet tone",
    "pink": "Pink or rose tone",
    "sedan": "Sedan with separate trunk",
    "suv": "SUV with tall enclosed body",
    "hatch": "Hatchback with rear hatch",
    "pickup": "Pickup with open cargo bed",
    "bus": "Bus for many passengers",
    "motorcycle": "Motorcycle with two wheels",
    "safety_vest": "Reflective safety vest",
    "jacket_coat": "Jacket or outer coat",
    "shirt_tshirt": "Shirt or T-shirt",
    "backpack": "Backpack carried on the back",
    "bag_or_box": "Bag or box carried by hand",
}


def validate_config(
    config: dict[str, Any],
    selected: Iterable[str] | None = None,
    supported_adapters: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Validate model IDs, adapter names, revisions, and credential settings."""
    specs = config.get("models", [])
    model_ids = {spec["id"] for spec in specs}
    if not specs or len(model_ids) != len(specs):
        raise ValueError("Config needs models with unique IDs")

    if selected:
        selected_set = set(selected)
        unknown_ids = selected_set - model_ids
        if unknown_ids:
            raise ValueError(f"Unknown model IDs: {sorted(unknown_ids)}")
        specs = [spec for spec in specs if spec["id"] in selected_set]

    allowed_adapters = set(supported_adapters or KNOWN_ADAPTERS)
    for spec in specs:
        model_id = spec["id"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", model_id):
            raise ValueError("Model ID must be a filename-safe label")

        adapter = spec["adapter"]
        if adapter not in allowed_adapters and not adapter.startswith("python:"):
            raise ValueError(f"Unsupported adapter: {adapter}")

        credential_fields = ["token", "api_key", "password", "authorization"]
        if any(field in spec for field in credential_fields):
            raise ValueError(
                "Use token_env, never literal credentials in the configuration"
            )

        local_hub_adapters = {"blip", "laya", "d1_omni"}
        if adapter in local_hub_adapters and not re.fullmatch(
            r"[a-f0-9]{40}", spec.get("revision", "")
        ):
            raise ValueError("Pin local Hub models to a full commit SHA")

        token_env = spec.get("token_env")
        if token_env and not re.fullmatch(r"[A-Z_][A-Z0-9_]*", token_env):
            raise ValueError("token_env must name an environment variable")

        image_encoding = spec.get("image_encoding", "data_url")
        if image_encoding not in {"data_url", "base64"}:
            raise ValueError("image_encoding must be data_url or base64")

    return specs


def expand_specs(specs: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    """Expand each model into the prompt profiles selected by ``mode``."""
    if mode not in MODES:
        raise ValueError("Comparação inválida.")

    expanded: list[dict[str, Any]] = []
    for spec in specs:
        profiles = PROFILES.get(spec["adapter"])
        if not profiles or mode == "baseline":
            expanded.append(dict(spec))
            continue

        for profile in profiles:
            if (
                profile["group"] != "baseline"
                and mode != "all"
                and profile["group"] != mode
            ):
                continue
            expanded.append(
                dict(
                    spec,
                    id=f"{spec['id']}--{profile['id']}",
                    base_model=spec["id"],
                    profile=profile["id"],
                )
            )
    return expanded


def validate_question_plan(
    contract: dict[str, Any], plan: int | None, domain_name: str
) -> None:
    """Validate that a question plan exists and covers the requested domain."""
    if plan is None:
        return
    plans = contract.get("question_plans", {})
    if str(plan) not in plans:
        raise ValueError(f"Question plan {plan} is not defined in the contract")
    keys = plans[str(plan)]
    if len(keys) != plan or len(set(keys)) != len(keys):
        raise ValueError(f"Question plan {plan} must contain {plan} unique keys")
    domain = contract["domains"][domain_name]
    missing = [key for key in keys if key not in domain["questions"]]
    if missing:
        raise ValueError(
            f"Question plan {plan} has unknown fields for {domain_name}: "
            + ", ".join(missing)
        )


def _fields_for_item(
    contract: dict[str, Any], item: dict[str, Any], plan: int | None
) -> list[str]:
    """Return the ordered question fields selected for one manifest item."""
    domain = contract["domains"][item["domain"]]
    if plan is not None:
        validate_question_plan(contract, plan, item["domain"])
        return list(contract["question_plans"][str(plan)])
    if item.get("task_fields"):
        return list(item["task_fields"])
    if item.get("task_field"):
        return [item["task_field"]]
    return list(domain["questions"])


def item_contract(
    contract: dict[str, Any], item: dict[str, Any], question_plan: int | None = None
) -> dict[str, Any]:
    """Return a contract narrowed to the fields required by one manifest item."""
    result = deepcopy(contract)
    domain = result["domains"][item["domain"]]
    fields = _fields_for_item(contract, item, question_plan)
    domain["questions"] = {
        key: value for key, value in domain["questions"].items() if key in fields
    }
    domain["prompts"] = {
        key: value for key, value in domain["prompts"].items() if key in fields
    }

    if item.get("question") and len(fields) == 1:
        field = fields[0]
        domain["prompts"][field] = item["question"]
        domain["questions"][field]["instructions"] = item["question"]
    return result


def questions(
    spec: dict[str, Any], contract: dict[str, Any], domain: str
) -> dict[str, Any]:
    """Build the model-specific question choices for a domain."""
    result = deepcopy(contract["domains"][domain]["questions"])
    if spec.get("profile") == "native_descriptive":
        for question in result.values():
            question["criteria"] = {
                key: DESCRIPTIONS.get(key, f"{label}: visible {label.lower()}")
                for key, label in question["criteria"].items()
            }
    return result


def prompts(
    spec: dict[str, Any], contract: dict[str, Any], domain: str
) -> dict[str, str]:
    """Build the free text prompt variants requested by a model profile."""
    result: dict[str, str] = {}
    profile = spec.get("profile", "short_open")
    domain_contract = contract["domains"][domain]

    for key, prompt in domain_contract["prompts"].items():
        choices = domain_contract["questions"][key]["criteria"]
        if profile == "short_options":
            prompt += " Choose one: " + ", ".join(choices.values()) + "."
        elif profile == "long_descriptions":
            descriptions = "; ".join(
                DESCRIPTIONS.get(choice, f"{label}: visible {label.lower()}")
                for choice, label in choices.items()
            )
            prompt += (
                " Choose the visible attribute from: "
                + descriptions
                + ". Return one label."
            )
        elif profile == "structured_json":
            prompt += (
                ' Return only a JSON object with exactly one key: {"'
                + key
                + '": "<label>"}. Allowed labels: '
                + ", ".join(choices)
                + "."
            )
        result[key] = prompt
    return result


def describe(
    spec: dict[str, Any], contract: dict[str, Any], domain: str
) -> dict[str, Any]:
    """Describe one model protocol and its observable evaluation metrics."""
    adapter = spec["adapter"]
    model_questions = questions(spec, contract, domain)
    default_profile = "short_open" if adapter == "blip" else "native_short"
    profile = spec.get("profile", default_profile)
    serial = profile in {"short_serial", "native_serial"}

    if adapter == "blip":
        output_format = (
            "JSON textual solicitado; validação estrita"
            if profile == "structured_json"
            else "Texto gerado e normalizado"
        )
        request: dict[str, Any] = {
            "images": ["<imagem RGB, sem dados binários neste exemplo>"],
            "text": prompts(spec, contract, domain),
        }
    else:
        output_format = (
            "JSON com chave por atributo e escolha validada"
            if adapter == "vllm_openai"
            else "answers.<atributo>.choice (alternativa nativa)"
        )
        if adapter == "vllm_openai":
            request = {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "<perguntas do contrato>"},
                            {
                                "type": "image_url",
                                "image_url": {"url": "<imagem data URL>"},
                            },
                        ],
                    }
                ]
            }
        else:
            request = {"images": ["<imagem RGB>"], "questions": model_questions}

    return {
        "adapter": adapter,
        "base_model": spec.get("base_model", spec["id"]),
        "profile": profile,
        "question_type": (
            "Texto livre VQA"
            if adapter == "blip"
            else "choice: alternativas estruturadas"
        ),
        "output_format": output_format,
        "request_mode": (
            "Uma chamada por atributo"
            if serial
            else "Batch de perguntas com imagem repetida"
            if adapter == "blip"
            else "Um request com todas as perguntas"
        ),
        "calls_per_photo": len(model_questions) if serial else 1,
        "generation": (
            {
                "max_new_tokens": 64 if profile == "structured_json" else 12,
                "do_sample": False,
            }
            if adapter == "blip"
            else None
        ),
        "head_max_len": spec.get("head_max_len") if adapter == "laya" else None,
        "request": request,
        "metrics": [
            "Acurácia por atributo",
            "Precisão macro",
            "Recall macro",
            "F1 macro",
            "Aderência às alternativas antes da normalização",
            "Formato válido",
            "Ambiguidade",
            "Latência média, p50 e p95",
            "Chamadas de inferência por foto",
            "CPU e memória RSS",
        ],
    }


def _normalize_answer(value: Any) -> str:
    """Normalize answer text for adherence and ambiguity checks."""
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _text_diagnostics(value: Any, choices: dict[str, str]) -> tuple[bool, bool]:
    """Measure whether free text matches allowed labels and contains competing labels."""
    normalized = _normalize_answer(value)
    adherent = normalized in {
        _normalize_answer(item) for item in [*choices, *choices.values()]
    }

    hits = {
        key
        for key, label in choices.items()
        if re.search(
            r"(?<!\w)" + re.escape(_normalize_answer(label)) + r"(?!\w)",
            normalized,
        )
    }
    hits = {
        key
        for key in hits
        if not any(
            key != other
            and _normalize_answer(choices[key]) in _normalize_answer(choices[other])
            for other in hits
        )
    }
    return adherent, len(hits) > 1


def output_diagnostics(
    spec: dict[str, Any],
    contract: dict[str, Any],
    domain: str,
    raw: dict[str, Any],
) -> dict[str, dict[str, bool]]:
    """Measure formatting, answer adherence and ambiguity per question."""
    result: dict[str, dict[str, bool]] = {}
    for key, question in contract["domains"][domain]["questions"].items():
        if spec["adapter"] == "blip":
            value = raw.get(key, "")
            format_valid = isinstance(value, str) and bool(value.strip())

            if spec.get("profile") == "structured_json":
                try:
                    parsed = json.loads(value)
                    format_valid = (
                        isinstance(parsed, dict)
                        and set(parsed) == {key}
                        and isinstance(parsed[key], str)
                    )
                    value = parsed[key] if format_valid else ""
                except (ValueError, KeyError, TypeError):
                    format_valid = False
                    value = ""

            choices = question["criteria"]
            adherent, ambiguous = _text_diagnostics(value, choices)
            if spec.get("profile") == "structured_json":
                adherent = isinstance(value, str) and value in choices
                format_valid = bool(format_valid and adherent)
        else:
            value = raw.get("answers", {}).get(key, {}).get("choice")
            format_valid = isinstance(value, str)
            adherent = value in question["criteria"]
            ambiguous = False

        result[key] = {
            "format_valid": format_valid,
            "adherent": adherent,
            "ambiguous": ambiguous,
        }
    return result
