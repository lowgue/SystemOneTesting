# Agent Guidelines

## Spec-Driven Development (mandatory)

- **Specs first**: `specs/` is the canonical source of requirements, architecture constraints, and planned work. Never implement a feature or fix a bug without first reading the relevant spec in `specs/` and creating or updating a spec describing the change, contracts, edge cases, and acceptance criteria.
- **Required workflow**:
  1. Read `specs/README.md`, the relevant `specs/*.md`, `GLOSSARY.md`, and `docs/adr/`.
  2. Create or update the spec in `specs/` before editing implementation files (mark new unbuilt work as `proposed`, active work as `in_progress`, and verified work as `implemented`).
  3. Add or update unit tests in `tests/` matching the spec's acceptance criteria.
  4. Implement the smallest complete change following the DDD layer boundaries below.
  5. Run the test suite (`.venv/bin/python -m unittest discover -s tests -v`) after the final edit.

## Domain-Driven Design (DDD) boundaries

- Keep `vision_bench/` separated into four strict layers:
  - `vision_bench/domain/`: pure business rules (contracts, question plans, manifest structure validation, text normalization, absence gate, deterministic fingerprinting). Zero `subprocess`, HTTP, CLI, or `os.environ` side effects.
  - `vision_bench/application/`: use-case orchestration (`benchmark`, `dataset_bundle`, `comparison`) coordinating `domain` and `infrastructure`. Must not import `presentation`.
  - `vision_bench/infrastructure/`: `.env` loading (`env.py`), filesystem/JSON/SHA-256 (`storage.py`), GPU/runtime probing (`gpu.py`, `runtime.py`), process/server management (`process.py`, `clef.py`), and model `adapters/`.
  - `vision_bench/presentation/`: `cli.py` and `reporting/` (`report.py`, `dataset_metrics.py`, `charts/`).
- **Reuse, never duplicate**: scripts in `scripts/` must stay thin orchestration wrappers that reuse `vision_bench.infrastructure`, `vision_bench.application`, and `vision_bench.domain` (never reimplement `sha256`, JSON helpers, `.env` parsing, process shutdown, or GPU probing).
- **Configuration via `.env`**: load defaults via `vision_bench.infrastructure.env.load_dotenv()` (shell environment variables always take precedence). Never commit real secrets or `.env`; update `.env.example` when adding environment variables.

## Python code and docstrings

- Write Python docstrings with triple double quotes for every module, class, function, and method. Describe purpose and, where useful, inputs, return values, side effects, errors, and behavioral constraints. Test docstrings should state the behavior being checked.
- Add type hints to public interfaces. Use descriptive names, standard four-space indentation, one statement per line, and small modules and functions with a single clear responsibility.
- Keep one authoritative implementation and import path. Put model request logic in its model adapter module (`vision_bench/infrastructure/adapters/`), request and prompt contracts in `benchmarks/contracts/`, and chart generation in `vision_bench/presentation/reporting/charts/`.
- Do not add minified code, semicolon-separated logic, executable one-line function bodies, large modules that mix unrelated adapters, or duplicate compatibility modules that only re-export another implementation. When editing existing code, improve these patterns instead of copying them.
- These rules apply to project-maintained Python code, including scripts and tests. Do not reformat generated files, vendored code, or external submodules as project source.

## Agent skills

### Issue tracker

GitHub issues on `lowgue/SystemOneTesting`. See `docs/agents/issue-tracker.md`.

### Triage labels

Five canonical roles: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context repository (`GLOSSARY.md` + `docs/adr/` at root). See `docs/agents/domain.md`.
