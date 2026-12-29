# Engram

Engram gives coding agents a way to carry decisions, preferences, and fixes across sessions.
It stores each memory as a structured, dated card so the next agent can find what the team decided and why.

For example, a project card might say “Run integration tests serially because they share a database.”
If the team later isolates each test, you can replace that advice while keeping the history of the decision.

## Quickstart

Try recall from a source checkout with `uv` and Python 3.14 or newer. After dependency installation,
the evaluation runs offline on fictional data with the provider disabled. It needs no API key and leaves your memory store alone.

```bash
uv sync --locked --extra dev
uv run --locked engram --help
uv run --locked python -m evals.recall
```

Look for `Live: skipped: provider disabled`. The report shows how often the expected card ranks first
or in the top five, along with queries that should return no cards.

## How memory works

An agent can start a session with a project brief from `recall_context`, then ask for individual cards as questions come up.
Pass the working directory or repository name as `project` on each scoped call. Recall includes global cards alongside project cards.
Without a project, Engram tries to infer one from the query and can search across projects.

- **Recall.** `recall` ranks eligible cards with BM25 using their text, retrieval hints, tags, and scope.
  Strong matches return directly without embeddings, a vector database, or a model call.
- **Save.** `remember` extracts cards from plain language and compares them with nearby memories to identify duplicates,
  replacements, and facts to retire. Each card can carry a stable memory key and hints for future searches.
- **Review.** Use `suggest_memories` to queue proposals. Inspect them with `list_candidates`, then approve or reject
  specific IDs. Engram rechecks the source revisions of proposed replacements before approval.
- **Correct.** `correct_memory` supersedes a wrong card. Use `mark_stale` to exclude outdated advice from recall
  while keeping it available for inspection. `forget` is a soft delete.

## Storage and provider calls

Engram keeps its event log in `~/.engram/data` by default. Set `ENGRAM_DATA_DIR` to use a separate store.
Project scope filters search results. Use separate stores to keep unrelated data apart.

Provider calls can send queries, input text, and relevant cards to OpenAI and incur charges.
Supply `OPENAI_API_KEY` through the process environment. Keep credentials out of memory cards and committed client configuration.

- **Saving and importing** use OpenAI for extraction and reconciliation. `doctor --check-provider` also makes a live call.
- **Weak matches** can trigger model selection. Answer mode asks the model for claims over a limited set of cards.
  Engram validates the references and renders citations. If the provider fails, recall returns cards with a warning.
- **Background upkeep** runs by default in the MCP server. It checks file references and can call OpenAI to consolidate
  cards and build project briefs. A changed source invalidates its brief. Set `ENGRAM_MAINTENANCE_ENABLED=false` to disable background upkeep.

Local writes record event IDs before applying a batch so interrupted writes can resume safely.
Optional Git sync shares history across machines. Locks protect one data directory at a time.
Upgrade every writer before concurrent candidate review. Git-backed stores refuse purge and compaction because merges can restore old events.

## Connect an agent or use the CLI

Use the Model Context Protocol (MCP) server to give an agent tools, or run CLI commands to inspect and query the store yourself.
Both call the same operations. A shared `Runtime` manages the store, provider client, and background tasks.
The CLI flag `--json` returns the same result fields as MCP structured content.

### MCP

Bare `engram` starts the server over stdio. Replace `/path/to/engram` with the absolute path to this checkout in your client configuration.

```json
{
  "mcpServers": {
    "engram": {
      "command": "uv",
      "args": ["run", "--locked", "--directory", "/path/to/engram", "engram"]
    }
  }
}
```

For a client that connects over HTTP, start the server below and use `http://127.0.0.1:7422/mcp`.
The stateless Streamable HTTP transport binds to loopback and lets clients reconnect after a restart.

```bash
uv run --locked engram serve --transport http
```

### CLI

These examples use your configured store. Replace `~/dev/app` with your working directory.

```bash
uv run --locked engram inspect --json --limit 20
uv run --locked engram recall "editor preference" --project ~/dev/app
```

## Evaluate and verify changes

The [evaluation datasets](evals/datasets) ship in the checkout alongside the scoring rules and runners.
Run the other offline evaluations as modules from the repository root. The wheel excludes `evals`.

```bash
uv run --locked python -m evals.cross_project
uv run --locked python -m evals.extraction_quality
uv run --locked python -m evals.memory_audit
uv run --locked python -m evals.tiers
```

Reports identify the dataset digest, selector version, code revision when available, working tree state, and provider status.
Fixture scores measure deterministic behavior. To measure live extraction quality, run `evals.extraction_quality`
with `--live` and `ENGRAM_EVAL_PROVIDER=1`. This spends provider tokens.

For development, run `just check` for static checks and offline tests, then `just verify` for isolated smoke tests.
Install optional Git hooks with `uv run --locked --extra dev pre-commit install`.

## Documentation

- [Tools and commands](docs/mcp-tools.md) maps MCP tools to CLI commands and explains result fields.
- [Configuration](docs/config.md) lists environment variables and their defaults.
- [Architecture](docs/architecture.md) traces a request through extraction, recall, and upkeep.
- [Data and transactions](docs/data.md) describes card fields, event history, and crash recovery.
- [Cross-machine sync](docs/sync.md) covers Git setup, merge behavior, and recovery.
