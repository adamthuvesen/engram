# Architecture

CLI and MCP adapters call shared operations. One `Runtime` owns the store facade, provider client, settings scope, and background tasks.

```text
cli.py / server.py
        ↓
operations/ ← runtime.py
        ↓
extraction / recall / maintenance
        ↓
storage public APIs + core contracts + llm provider protocol
```

## Ownership and entrypoints

`runtime.py` binds settings and the completion client for each operation.
It recovers the store before serving ordinary snapshots. Shutdown waits for owned tasks and closes the provider connection pool.
Separate runtimes can run in one process without sharing settings or provider clients.

`server.py` registers stable MCP tools with FastMCP. It validates rendering options before dispatch.
`cli.py` registers CLI handlers and aliases. Both surfaces render the same `OperationResult` envelope.
`operations` exports the operations both surfaces call. `operations.results` owns `OperationResult`, exit codes, and shared validation failures. `operations.stores` resolves the store and project scope.
The domain modules are `memories`, `candidates`, `recall`, `facts`, and `maintenance`.
`core.operation_models` contains typed operation payloads. `core.interfaces` contains JSON values, errors, warnings, and limits.

## Domain and persistence

`core.models` defines persisted facts, events, candidate snapshots, recall records, and materialized lifecycle state.
Legacy event categories decode through an explicit compatibility path. Provider proposals use the current strict schema.
`core.fact_state.is_fact_eligible` supplies the shared active-memory policy.
`core.projects` canonicalizes project paths and records checkout locations.

`core.fact_format` renders facts as dated card lines.
`storage.store` exposes sync operations. `storage.async_store` is the async facade over them.
`storage.changes` defines `ChangeSet` and the results that the store returns.
`storage.transactions` owns local exclusion, durable intent, recovery, and event-log writes.
Fact events, candidate snapshots, and approval journals share one durable JSONL append
protocol. Fact and candidate repairs share the atomic replacement protocol; their schemas
and transaction boundaries remain distinct.
`storage.candidates` materializes append-only review history and plans candidate approval transactions.
`storage.compaction` collapses the event log to its minimal events.
`storage.jsonl` provides validated JSONL reading.
`storage.search` owns BM25 scoring and coverage. `storage.sync` integrates Git snapshots under the store lock.

`ChangeSet.expected` records revisions for every read dependency, including facts that the batch does not mutate.
With `require_eligible`, storage also checks each dependency against the active-memory policy under the same lock.

Fact batches first persist local intent with exact event IDs, payloads, and timestamps.
Recovery appends only missing events. Candidate approvals journal exact promoted identities and candidate decisions.
Ordinary snapshots refuse unresolved intent and corrupt rows. Diagnostic readers can inspect valid rows without recovery writes.
These guarantees apply to one data directory. Git integration does not provide distributed serializable transactions.
See [data](data.md) and [sync](sync.md) for migration constraints and crash behavior.

## Extraction

`extraction.observer` selects neighboring facts, requests one structured extraction response, and validates references before applying changes.
Replacement, retirement, and duplicate decisions require unchanged, eligible dependencies. This validation also applies before queuing proposals.
Ingest retries once with fresh neighbors, then reports conflicting decisions as unresolved.
It preserves independent valid proposals when another provider decision is unresolved.
New queued replacements record source revisions for storage to validate again during approval.
`extraction.importer` imports reviewed source files through the same operation contracts.
`core.structured_outputs` owns strict provider schemas. Invalid provider data must remain visible as a failure or unresolved decision.

## Recall

`recall.retriever.recall_result` returns the authoritative `RecallResult`.
It contains candidate, selected, delivered, and cited evidence with unchanged lexical scores and coverage.
The tuple-returning `recall_with_provenance` remains a compatibility adapter.

BM25 ranks cards without embeddings or a vector database. Lexical cards require both the coverage floor and the relative-score cutoff.
Weak hits can use one provider selection call. Answer mode caps the provider evidence before generating structured claims.
The renderer validates fact references and generates citations. It preserves ordinary hashes, dates, and numbers in claim text.
Provider failures return bounded cards with an explicit warning and error trace when requested.

`core.provenance` derives source metadata and traces from the same evidence.
Legacy `cited_fact_ids` includes delivered cards. Internal `cited` evidence tracks answer references.
Usage distinguishes attempts, completions, failures, and unknown counters. Legacy `llm_calls` counts successful recall operations.

## Provider and upkeep

`llm.CompletionClient` is the typed injectable provider dependency.
`OpenAICompletionClient` creates the SDK connection lazily and exposes `aclose`.
Runtime binding shares one connection pool across extraction, recall, and upkeep.
Standalone compatibility helpers close their temporary client after each call.
Structured model calls use the installed SDK parser.

`maintenance.upkeep` owns step ordering and per-machine upkeep exclusion.
Anchor verification confines file checks to checkout roots and keeps missing evidence distinct from unreadable evidence.
Consolidation validates every cluster input before mutation, including unchanged cards.
Changed or ineligible inputs abort the cluster. Upkeep reports conflicts and schedules bounded retries.
Project briefs record the exact source revisions used to create them.
Recall invalidates a brief when an eligible source changes or disappears.

## Evaluation and checks

The old test scripts remain thin entrypoints. Run these modules from the repository root after `uv sync --locked --extra dev`.
They use disabled or fixture providers by default. The [datasets](../evals/datasets) and runners
live in the checkout alongside the scoring rules, labels, and thresholds.

```bash
uv run --locked python -m evals.recall
uv run --locked python -m evals.cross_project
uv run --locked python -m evals.extraction_quality
uv run --locked python -m evals.memory_audit
uv run --locked python -m evals.tiers
```

Reports identify the dataset digest, selector version, code revision when available, working tree state, and provider status.
Offline scores measure behavior on these fixtures. To evaluate live extraction, add `--live` to the
`evals.extraction_quality` command and set `ENGRAM_EVAL_PROVIDER=1`. This sends data to OpenAI and spends provider tokens.

For development, run `just check` for static checks and offline tests, then `just verify` for isolated smoke tests.
Install optional Git hooks with `uv run --locked --extra dev pre-commit install`.

### Verification

The top-level `tools` package holds the development lanes. Neither `evals` nor `tools` ships in the wheel.
`tools.verify` defines the commands behind `just check`, `just slow`, and CI.
`tools.boundaries` checks private storage imports and sync-store bypasses in async application code.
`tools.reference` generates Settings and command references from source registrations.
`tools.smoke` verifies stdio, loopback HTTP, errors, and restart persistence using temporary data.
The package profile installs locked dependencies and the wheel outside the checkout, then runs `tools.smoke` from the checkout against that installed package.

`pyproject.toml` runs basedpyright in strict mode on `src`, `evals`, `tools`, and `tests`. The verify skill has its own `pyrightconfig.json`, and `check` runs it as a second project because basedpyright skips dot folders. The type check must report zero errors, with no baseline file.
Default pytest cannot run Git transport fixtures without the explicit `--run-sync-transport` option.

## Enforced Rules

Repo-relative citations identify the checks behind the root guide and are not an unconditional reading requirement.

| Rule | Enforced by |
| --- | --- |
| Validate and recover fact batches before ordinary snapshots. | `src/engram/storage/transactions.py`, `tests/test_storage_transactions.py::test_recovery_reuses_exact_events_and_replays_twice` |
| Use the shared lifecycle eligibility policy. | `src/engram/core/fact_state.py`, `tests/test_storage_transactions.py::test_required_dependencies_must_be_eligible_without_revision_change` |
| Use public storage APIs and async facades. | `tools/boundaries.py`, `tests/test_tooling.py::test_boundary_rejects_private_policies_and_sync_async_bypasses` |
| Keep runtime resource ownership explicit. | `src/engram/runtime.py`, `tests/test_runtime.py::test_provider_closes_when_final_sync_fails` |
| Keep generated references aligned with source. | `tools/reference.py`, `tests/test_tooling.py::test_generated_references_are_current` |
| Tests never call a live provider. | `tests/conftest.py`, `tests/test_tooling.py::test_tests_cannot_reach_live_provider` |
| Live evals refuse without `ENGRAM_EVAL_PROVIDER=1`. | `evals/extraction_quality.py::extract_live_provider_outputs`, `tests/test_extraction_quality_evals.py::test_live_extraction_refuses_without_approval` |
| `just verify control` must observe FAIL before a verify pass counts. | `.agents/skills/verify-engram/drives.py::control` |
| A verify run fails when it changes the checkout, ignored paths and git state included. | `.agents/skills/verify-engram/verify::checkout_changes` |
| Tests use a temporary store, never the live `~/.engram/data`. | `tests/conftest.py::_isolated_store`, `tests/test_config.py::test_tests_never_default_to_the_live_store` |
| A verify run fails when a drive runs `curl`, `wget`, `ssh`, `scp`, `gh`, `git push`, or `uv publish`. | `.agents/skills/verify-engram/verify::install_tripwires` |
| Git transport tests need explicit opt-in. | `tests/conftest.py`, `tests/test_tooling.py::test_wrong_marker_expression_cannot_enable_git_push_fixtures` |
| Only `src/engram/llm/client.py` and `tests/test_llm.py` import the OpenAI SDK or HTTP clients, and only `tools/smoke.py` opens sockets. | `pyproject.toml::"openai".msg`, `pyproject.toml::"socket".msg`, `tests/test_strict_mode.py::test_ban_owners_import_only_the_modules_they_own`, `tests/test_strict_mode.py::test_no_file_suppresses_an_import_ban` |
| Source code reads the clock and makes fresh ids only through `src/engram/core/clock.py` and `src/engram/core/ids.py`. | `pyproject.toml::"datetime.datetime.now".msg`, `pyproject.toml::"uuid.uuid4".msg`, `tests/test_strict_mode.py::test_ban_owners_import_only_the_modules_they_own` |
| Every skip and xfail mark gives a non-empty reason | `tests/test_strict_mode.py::test_every_skip_gives_a_reason` |
