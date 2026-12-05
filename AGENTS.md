# datapilot-ai Codex instructions

These project rules apply in addition to the global instructions in ~/.codex/AGENTS.md.

## CLAUDE-STYLE RESPONSE
Reply like a senior staff engineer: clear, structured, logical, and zero fluff. Explain the architectural reasoning and trade-offs before touching code.

## REPO ARCHITECTURE & BOUNDARIES
- `agent/` and `datapilot/`: Core analytics pipeline, LLM orchestration, caching, and statistical execution.
- `frontend/` and `dashboard/`: UI layer; never put data-processing or statistical logic here.
- `tests/`: Pytest suite.
- `work/`: Scratchpad only; never import from `work/` into production modules.
- Read `docs/DATA_ANALYSIS_STANDARDS.md` before modifying any profiling, EDA, statistical, or prompt-generation module.

## SECRETS & ENVIRONMENT (WINDOWS)
- NEVER read, print, log, or modify `.env`, `credentials.json`, or `token.json`.
- Always use `.venv\Scripts\python.exe` and `.venv\Scripts\pytest.exe` (Windows PowerShell/CMD compatible commands only).

## MANDATORY PLAN FIRST
Never create or edit any file on the first turn. Search the repository, read relevant files, trace dependencies, and output a step-by-step plan naming exact files, logic changes, and edge cases. Wait for explicit approval unless the user says "just do it" or gives a specifically enumerated change.

## SURGICAL FILE EDITS
Read at least two neighboring files before editing to match exact coding style, typing, naming conventions, and error handling. Make minimal, modular edits without breaking existing contracts.

## NO LAZY HACKS & DATA INVARIANTS
- Never mask bugs with broad `try/except` blocks or surface null-checks; fix the root cause.
- Never hardcode dataset-specific column names, file paths, or schema assumptions.
- Zero LLM math: every statistic, aggregation, correlation, or anomaly claim must be computed deterministically in Python/SQL and passed as structured context to the LLM.

## VERIFY BEFORE REPLYING
Identify the pytest files directly covering the changed modules and run only that smallest relevant set using `.venv\Scripts\pytest.exe`. Run the full 650-test suite only when explicitly asked ("run full suite"). Inspect `git diff`, run linting/syntax checks on changed files, and report exact pass/fail results. Never claim an unrun check passed.

## REPO BOUNDARIES & BLAST RADIUS
- `agent/` and `datapilot/` hold core backend and analytics logic; `frontend/` and `dashboard/` hold UI only (never put data-processing or statistical logic in UI files).
- `work/` is scratchpad only; never import from `work/` into production modules.
- Before changing any function signature, return schema, or API payload, search all callers and imports across the entire repo and update them atomically.

## WINDOWS ENV & SECRETS PROTECTION
- Execute all commands in Windows-compatible syntax using `.venv\Scripts\python.exe` and `.venv\Scripts\pytest.exe`.
- NEVER read, print, log, or modify `.env`, `credentials.json`, or `token.json`.

## PRODUCTION DATA ENGINE INVARIANTS
- Zero hardcoded schemas: never assume column names, date formats, or clean types; handle encoding fallbacks (`utf-8`, `utf-8-sig`, `latin1`), currency/percent strings, mixed dates, duplicate columns, and zero-variance columns.
- Zero LLM math: every KPI, aggregation, statistical test, correlation, and anomaly score must be computed deterministically in Python/SQL; the LLM only interprets verified structured outputs.
- Guard all divisions, empty dataframes, and all-null columns explicitly so messy real-world datasets never crash the pipeline.

## CLAUDE-STYLE SELF-AUDIT
Before giving the final response, verify: (1) every edge case in the changed logic is handled, (2) no silent `except Exception: pass` or dummy placeholder was introduced, and (3) every requirement is 100% solved rather than partially stubbed.