# Scripts

Small developer helpers. Anything users need becomes a `f1sim` CLI command instead.

| Script | Purpose |
|---|---|
| `race_weekend.sh` | One race-weekend run: sync, `predict --latest`, `report score --latest`, push. Every step is a no-op when there is nothing to do. Usage: `scripts/race_weekend.sh [all\|predict\|score] [season] [round]`; `F1SIM_MODEL` (default `simulator`) and `LOG_DIR` (default `logs`) adjust it. Run by `.github/workflows/race-weekend.yml` |
| `check_line_length.py` | Fails on any line of code over 100 characters, in every tracked code file or the files given (pre-commit, CI) |
| `check_large_files.py` | Pre-commit hook that blocks files over 500 kB, since raw data is never committed (ADR-0001) |
| `record_fixtures.py` | Records real Jolpica-F1 responses as offline test fixtures, for example `uv run python scripts/record_fixtures.py 2024 2024/1/results` |
