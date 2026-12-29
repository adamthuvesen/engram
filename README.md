# Engram

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.14+](https://img.shields.io/badge/python-3.14%2B-blue.svg)](pyproject.toml)

Engram gives coding agents a memory that lasts across sessions. It stores decisions, preferences, and fixes
as structured, dated cards so agents can recall what a team decided and why.

## Quickstart

From a source checkout, use `uv` and Python 3.14+ to try recall on fictional data.
After installation, the evaluation runs offline without an API key or access to your memory store.

```bash
uv sync --locked --extra dev
uv run --locked engram --help
uv run --locked python -m evals.recall
```

Look for `Live: skipped: provider disabled` and the `recall@1` and `recall@5` scores.
See [evaluation and checks](docs/architecture.md#evaluation-and-checks) for more datasets and developer commands.

## How memory works

Start with a project brief from `recall_context`. Pass a working directory or repository name as `project`
to search that project and global cards. Without it, Engram infers scope from the query or searches across projects.

- **Recall.** `recall` ranks cards by text, hints, tags, and scope using BM25. Strong matches need no model call.
- **Save.** `remember` extracts cards from plain language and checks existing memories for duplicates, replacements, or facts to retire.
- **Review.** Queue proposals with `suggest_memories`, inspect them with `list_candidates`, then approve or reject by ID.
- **Correct.** `correct_memory` replaces a card and preserves its history. `mark_stale` hides it from recall. `forget` soft-deletes it.

## Storage and provider calls

Engram stores events locally in `~/.engram/data`. Project scope filters results. For isolation, use separate
stores via `ENGRAM_DATA_DIR`. Git sync is optional.

Engram may send input text, queries, and relevant cards to OpenAI. These calls can incur charges. Set `OPENAI_API_KEY`
in the environment. Keep credentials out of cards and committed configuration.

- **Extraction.** Saving and importing use OpenAI. `doctor --check-provider` also makes a live call.
- **Recall.** Weak matches may need model selection. Answer mode uses a model and cites validated cards.
  If the provider fails, recall returns cards with a warning.
- **Upkeep.** The MCP server can call OpenAI to consolidate cards and build briefs.
  Background upkeep runs by default. Disable it with `ENGRAM_MAINTENANCE_ENABLED=false`.

## Connect an agent or use the CLI

Use the Model Context Protocol (MCP) server for agents or the CLI for direct access.
Both share the same operations. CLI `--json` returns the same fields as MCP structured content.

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

For Streamable HTTP, run the server on loopback and connect to `http://127.0.0.1:7422/mcp`.

```bash
uv run --locked engram serve --transport http
```

### CLI

These examples use your configured store. Replace `~/dev/app` with your working directory.

```bash
uv run --locked engram inspect --json --limit 20
uv run --locked engram recall "editor preference" --project ~/dev/app
```

## Documentation

- [Tools and commands](docs/mcp-tools.md) maps MCP tools to CLI commands and explains result fields.
- [Configuration](docs/config.md) lists environment variables and their defaults.
- [Architecture](docs/architecture.md) traces a request through extraction, recall, and upkeep.
- [Data and transactions](docs/data.md) describes card fields, event history, and crash recovery.
- [Cross-machine sync](docs/sync.md) covers Git setup, merge behavior, and recovery.
