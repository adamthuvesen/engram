# Engram

Engram serves structured coding-agent memory through MCP and a CLI using BM25, an event log and the OpenAI SDK.

## Run and prove

- `uv sync --locked --extra dev` installs dependencies. `just check` runs static checks and the offline suite; `just fix` applies lint/format fixers. `just slow` adds subprocess and installed-wheel smokes.
- Prove changes with `just verify` ([verify-engram skill](.agents/skills/verify-engram/SKILL.md)); missing prerequisites and excluded profiles are reported.
- `just verify-sync` pushes to temporary local Git remotes; CI runs it after the offline suite in the check job, but locally the machine-level push freeze can refuse it. Keep Git transport fixtures explicitly opt-in.
- `just reference` regenerates references after changing MCP/CLI registration or Settings descriptions. Evals run as modules (e.g. `uv run --locked python -m evals.recall`).

## Boundaries and navigation

- Preserve MCP tool names, persisted events and documented adapters. Upgrade all writers before concurrent review; local storage does not guarantee distributed serializability. Validate and recover fact batches before ordinary snapshots; use shared eligibility policy and public storage APIs.
- Tests use temporary stores, never live `~/.engram/data` or a live provider. Live evals require `ENGRAM_EVAL_PROVIDER=1`.
- User-triggered `remember`, ingest, `recall` answer mode and `doctor --check-provider` call OpenAI by design, as does configured daemon upkeep. These are existing workflows, not permission to start new paid experiments.

| Change | Guide |
| --- | --- |
| Subsystem, recall, providers and upkeep | [Architecture](docs/architecture.md) |
| Persistence | [Data](docs/data.md) |
| Git sync | [Sync](docs/sync.md) |
| Settings | [Configuration](docs/config.md) |
| MCP or CLI surface | [Generated tool reference](docs/mcp-tools.md) |

Use `Settings` descriptions for new settings. See the [complete enforcement matrix](docs/architecture.md#enforced-rules) for exact checks and owner restrictions.

## Enforced Rules

| Rule | Enforced by |
| --- | --- |
| Validate and recover fact batches before ordinary snapshots. | `src/engram/storage/transactions.py`, `tests/test_storage_transactions.py::test_recovery_reuses_exact_events_and_replays_twice` |
| Tests never call a live provider. | `tests/conftest.py`, `tests/test_tooling.py::test_tests_cannot_reach_live_provider` |
| Live evals refuse without `ENGRAM_EVAL_PROVIDER=1`. | `evals/extraction_quality.py::extract_live_provider_outputs`, `tests/test_extraction_quality_evals.py::test_live_extraction_refuses_without_approval` |
| `just verify control` must observe FAIL before a verify pass counts. | `.agents/skills/verify-engram/drives.py::control` |
| Tests use a temporary store, never the live `~/.engram/data`. | `tests/conftest.py::_isolated_store`, `tests/test_config.py::test_tests_never_default_to_the_live_store` |
