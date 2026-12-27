"""Tests for memory correction, merge, and stale-marking workflows."""

from __future__ import annotations

import asyncio
import tempfile
from datetime import timedelta
from pathlib import Path

import pytest

from engram import server
from engram.core import clock
from engram.core.models import (
    CandidateStatus,
    Durability,
    Fact,
    FactCategory,
    MemoryCandidate,
    RecallRecord,
)
from engram.operations import recall, rename_project
from engram.storage.async_store import AsyncFactStore
from engram.storage.store import FactStore
from tests.mcp_helpers import call_tool


def _make_store() -> FactStore:
    return FactStore(data_dir=Path(tempfile.mkdtemp()))


def _setup_server(monkeypatch) -> FactStore:
    store = _make_store()
    monkeypatch.setattr(
        server,
        "mcp",
        server.create_mcp(AsyncFactStore(store)),
        raising=False,
    )
    return store


async def _call(tool_name: str, **kwargs):
    return await call_tool(server.mcp, tool_name, kwargs)


def _structured(result):
    return result[1]


def test_correct_fact_creates_replacement_with_supersedes():
    store = _make_store()
    store.append_facts(
        [
            Fact(
                id="oldaaaaaaaaa",
                category=FactCategory.preference,
                memory_key="editor-preference",
                content="prefers vim",
                retrieval_hints=["preferred editor"],
                source_group_id="source-group",
            )
        ]
    )

    new = store.correct_fact("oldaaaaaaaaa", "prefers neovim", reason="user updated")
    assert new is not None
    assert new.supersedes == "oldaaaaaaaaa"
    assert new.content == "prefers neovim"
    assert new.memory_key == "editor-preference"
    assert new.retrieval_hints == ["preferred editor"]
    assert new.source_group_id == "source-group"

    # Old fact is dropped from active recall via reduced confidence.
    active_ids = [f.id for f in store.load_active_facts()]
    assert "oldaaaaaaaaa" not in active_ids
    assert new.id in active_ids


def test_correct_fact_clears_stale_state_on_the_replacement():
    store = _make_store()
    store.append_facts(
        [Fact(id="staleaaaaaaa", category=FactCategory.preference, content="prefers vim")]
    )
    assert store.mark_stale("staleaaaaaaa", reason="outdated") is not None

    new = store.correct_fact("staleaaaaaaa", "prefers neovim")
    assert new is not None
    assert not new.stale
    assert new.id in [f.id for f in store.load_active_facts()]


def test_correct_fact_returns_none_for_missing():
    store = _make_store()
    assert store.correct_fact("doesnotexist", "anything") is None


def test_correct_fact_returns_none_for_forgotten():
    store = _make_store()
    fact = Fact(
        id="forgottenfac",
        category=FactCategory.preference,
        content="x",
        confidence=0.0,
    )
    store.append_facts([fact])
    assert store.correct_fact("forgottenfac", "y") is None


def test_correct_fact_append_failure_leaves_original_active(monkeypatch):
    """Failure inside ``append_events`` must leave the original fact active.

    In the event-log model ``correct_fact`` commits its supersedes + created
    events through ``append_events``; if that raises, no events land and the
    original fact remains the sole active record.
    """
    store = _make_store()
    store.append_facts(
        [
            Fact(
                id="oldaaaaaaaaa",
                category=FactCategory.preference,
                content="prefers vim",
            )
        ]
    )

    def fail_append(events):
        raise OSError("append failed")

    monkeypatch.setattr(store, "append_events", fail_append)

    with pytest.raises(OSError, match="append failed"):
        store.correct_fact("oldaaaaaaaaa", "prefers neovim")

    active = store.load_active_facts()
    assert len(active) == 1
    assert active[0].id == "oldaaaaaaaaa"
    assert active[0].content == "prefers vim"


def test_merge_facts_consolidates_two():
    store = _make_store()
    store.append_facts(
        [
            Fact(
                id="srcaaaaaaaaa",
                category=FactCategory.preference,
                memory_key="editor-preference",
                content="uses vim daily",
                retrieval_hints=["daily editor"],
                source_ref="conversation:editor-policy",
            ),
            Fact(
                id="srcbbbbbbbbb",
                category=FactCategory.preference,
                content="uses neovim daily",
            ),
        ]
    )

    result = store.merge_facts(
        ["srcaaaaaaaaa", "srcbbbbbbbbb"],
        "uses neovim daily",
        memory_key="editor-preference",
        retrieval_hints=["preferred editor", "daily editor"],
        reason="dedupe vim/neovim",
    )
    assert result is not None
    new_fact, superseded = result
    assert set(superseded) == {"srcaaaaaaaaa", "srcbbbbbbbbb"}
    assert new_fact.memory_key == "editor-preference"
    assert new_fact.retrieval_hints == ["preferred editor", "daily editor"]
    assert new_fact.consolidates == ["srcaaaaaaaaa", "srcbbbbbbbbb"]
    assert new_fact.source_ref == "conversation:editor-policy"

    active_ids = {f.id for f in store.load_active_facts()}
    assert new_fact.id in active_ids
    assert "srcaaaaaaaaa" not in active_ids
    assert "srcbbbbbbbbb" not in active_ids


def _card(fact_id: str, **fields) -> Fact:
    return Fact(id=fact_id, category=FactCategory.workflow, content=f"Card {fact_id}", **fields)


def test_merge_keeps_expiry_and_anchors_of_time_bound_sources():
    store = _make_store()
    later = clock.now() + timedelta(days=9)
    store.append_facts(
        [
            _card(
                "first",
                durability=Durability.ephemeral,
                expires_at=later - timedelta(days=4),
                anchors=["src/a.py"],
            ),
            _card(
                "second",
                durability=Durability.ephemeral,
                expires_at=later,
                anchors=["src/a.py", "src/b.py"],
                suspect_reason="missing: src/b.py",
            ),
        ]
    )

    assert store.merge_facts(["first", "second"], "merged") is not None

    (merged,) = store.load_active_facts()
    assert merged.durability is Durability.ephemeral
    assert merged.expires_at == later
    assert merged.anchors == ["src/a.py", "src/b.py"]
    assert merged.suspect_reason == "missing: src/b.py"


def test_merge_with_a_lasting_source_does_not_expire():
    store = _make_store()
    soon = clock.now() + timedelta(days=1)
    store.append_facts(
        [
            _card("brief", durability=Durability.ephemeral, expires_at=soon),
            _card("lasting", durability=Durability.durable),
        ]
    )

    assert store.merge_facts(["brief", "lasting"], "merged") is not None

    (merged,) = store.load_active_facts()
    assert merged.durability is Durability.durable
    assert merged.expires_at is None


def test_merging_expired_cards_produces_a_visible_card():
    store = _make_store()
    past = clock.now() - timedelta(days=1)
    store.append_facts(
        [
            _card("one", durability=Durability.ephemeral, expires_at=past),
            _card("two", durability=Durability.ephemeral, expires_at=past),
        ]
    )

    assert store.merge_facts(["one", "two"], "merged") is not None

    (merged,) = store.load_active_facts()
    assert merged.expires_at is not None
    assert merged.expires_at > clock.now()


def test_renamed_project_is_recallable_under_the_name_given():
    store = _make_store()
    store.append_facts([_card("a", project="old")])

    asyncio.run(rename_project("old", "MyApp", store=store))

    result = asyncio.run(recall("Card a", project="MyApp", store=store))
    assert "(id: a)" in result.text


def test_pending_replacement_survives_renaming_its_project():
    store = _make_store()
    store.append_facts([_card("source", project="old"), _card("edited", project="old")])
    revisions = {fact.id: fact.updated_at for fact in store.load_facts()}
    store.append_pending_candidates(
        [
            MemoryCandidate(
                id=f"replaces-{source}",
                category=FactCategory.workflow,
                content=f"Replaces {source}",
                project="old",
                replaces=[source],
                replaces_expected={source: revisions[source]},
            )
            for source in ("source", "edited")
        ]
    )
    store.update_fact("edited", content="Changed after the proposal")

    store.rename_project("old", "new")

    result = store.approve_candidates_result(["replaces-source", "replaces-edited"])
    assert set(result.approved) == {"replaces-source"}
    assert set(result.unresolved) == {"replaces-edited"}
    (pending,) = store.load_candidates(status=CandidateStatus.pending)
    assert pending.project == "new"


def test_recall_record_after_a_torn_row_stays_readable():
    store = _make_store()
    store.recall_log_path.write_text('{"query": "torn')

    store.log_recall(RecallRecord(query="next", tier=0, prefilter_count=0, latency_ms=1.0))

    records = FactStore.open_readonly(store.data_dir).load_recall_log()
    assert [record.query for record in records] == ["next"]


def test_merge_rejects_single_source():
    store = _make_store()
    store.append_facts(
        [
            Fact(id="aaaaaaaaaaaa", category=FactCategory.preference, content="a"),
        ]
    )
    assert store.merge_facts(["aaaaaaaaaaaa"], "merged") is None


def test_merge_rejects_duplicates_collapsed_below_two():
    store = _make_store()
    store.append_facts(
        [
            Fact(id="aaaaaaaaaaaa", category=FactCategory.preference, content="a"),
        ]
    )
    # Same ID twice collapses to one — invalid merge.
    assert store.merge_facts(["aaaaaaaaaaaa", "aaaaaaaaaaaa"], "merged") is None


def test_merge_rejects_mixed_projects():
    store = _make_store()
    store.append_facts(
        [
            Fact(
                id="aaaaaaaaaaaa",
                category=FactCategory.preference,
                content="a",
                project="proj1",
            ),
            Fact(
                id="bbbbbbbbbbbb",
                category=FactCategory.preference,
                content="b",
                project="proj2",
            ),
        ]
    )
    assert store.merge_facts(["aaaaaaaaaaaa", "bbbbbbbbbbbb"], "merged") is None


def test_merge_facts_append_failure_leaves_sources_active(monkeypatch):
    """Failure inside ``append_events`` must leave both source facts active."""
    store = _make_store()
    store.append_facts(
        [
            Fact(id="srcaaaaaaaaa", category=FactCategory.preference, content="a"),
            Fact(id="srcbbbbbbbbb", category=FactCategory.preference, content="b"),
        ]
    )

    def fail_append(events):
        raise OSError("append failed")

    monkeypatch.setattr(store, "append_events", fail_append)

    with pytest.raises(OSError, match="append failed"):
        store.merge_facts(["srcaaaaaaaaa", "srcbbbbbbbbb"], "merged")

    active_ids = {fact.id for fact in store.load_active_facts()}
    assert active_ids == {"srcaaaaaaaaa", "srcbbbbbbbbb"}


def test_mark_stale_excludes_from_active_recall():
    store = _make_store()
    store.append_facts([Fact(id="aaaaaaaaaaaa", category=FactCategory.preference, content="a")])
    fact = store.mark_stale("aaaaaaaaaaaa", reason="outdated")
    assert fact is not None
    assert fact.stale is True

    active_ids = [f.id for f in store.load_active_facts()]
    assert "aaaaaaaaaaaa" not in active_ids

    # But the fact is still inspectable with include_stale=True.
    all_ids = [f.id for f in store.load_active_facts(include_stale=True)]
    assert "aaaaaaaaaaaa" in all_ids


def test_mark_stale_returns_none_for_missing():
    store = _make_store()
    assert store.mark_stale("missingmissi") is None


def test_unmark_stale_restores_recall_eligibility():
    store = _make_store()
    store.append_facts(
        [
            Fact(
                id="aaaaaaaaaaaa",
                category=FactCategory.preference,
                content="a",
                stale=True,
            )
        ]
    )
    store.unmark_stale("aaaaaaaaaaaa")
    active_ids = [f.id for f in store.load_active_facts()]
    assert "aaaaaaaaaaaa" in active_ids


def test_correct_memory_mcp_success(monkeypatch):
    store = _setup_server(monkeypatch)
    store.append_facts(
        [
            Fact(
                id="oldaaaaaaaaa",
                category=FactCategory.preference,
                content="vim",
            )
        ]
    )
    result = asyncio.run(
        _call(
            "correct_memory",
            fact_id="oldaaaaaaaaa",
            new_content="neovim",
            reason="updated",
        )
    )
    parsed = _structured(result)
    assert parsed["status"] == "ok"
    assert parsed["data"]["superseded_fact_id"] == "oldaaaaaaaaa"


def test_correct_memory_mcp_not_found(monkeypatch):
    _setup_server(monkeypatch)
    result = asyncio.run(_call("correct_memory", fact_id="missingmissi", new_content="x"))
    parsed = _structured(result)
    assert parsed["status"] == "error"
    assert parsed["errors"][0]["code"] == "not_found"


def test_merge_memories_mcp_success(monkeypatch):
    store = _setup_server(monkeypatch)
    store.append_facts(
        [
            Fact(id="aaaaaaaaaaaa", category=FactCategory.preference, content="a"),
            Fact(id="bbbbbbbbbbbb", category=FactCategory.preference, content="b"),
        ]
    )
    result = asyncio.run(
        _call(
            "merge_memories",
            source_ids=["aaaaaaaaaaaa", "bbbbbbbbbbbb"],
            merged_content="merged",
        )
    )
    parsed = _structured(result)
    assert parsed["status"] == "ok"
    assert set(parsed["data"]["superseded_fact_ids"]) == {
        "aaaaaaaaaaaa",
        "bbbbbbbbbbbb",
    }


def test_merge_memories_mcp_validation_for_one_source(monkeypatch):
    _setup_server(monkeypatch)
    result = asyncio.run(_call("merge_memories", source_ids=["onlyoneonlyo"], merged_content="x"))
    parsed = _structured(result)
    assert parsed["status"] == "error"
    assert parsed["errors"][0]["code"] == "validation_error"


def test_mark_stale_mcp(monkeypatch):
    store = _setup_server(monkeypatch)
    store.append_facts([Fact(id="aaaaaaaaaaaa", category=FactCategory.preference, content="a")])
    result = asyncio.run(_call("mark_stale", fact_id="aaaaaaaaaaaa", reason="old"))
    parsed = _structured(result)
    assert parsed["status"] == "ok"
    assert parsed["data"]["stale"] is True


def test_inspect_excludes_stale_by_default(monkeypatch):
    store = _setup_server(monkeypatch)
    store.append_facts(
        [
            Fact(
                id="staleaaaaaaa",
                category=FactCategory.preference,
                content="stale",
                stale=True,
            ),
            Fact(
                id="liveaaaaaaaa",
                category=FactCategory.preference,
                content="live",
            ),
        ]
    )
    result = asyncio.run(_call("inspect", format="json"))
    parsed = _structured(result)
    ids = [f["id"] for f in parsed["data"]]
    assert "liveaaaaaaaa" in ids
    assert "staleaaaaaaa" not in ids


def test_inspect_with_include_stale_shows_stale(monkeypatch):
    store = _setup_server(monkeypatch)
    store.append_facts(
        [
            Fact(
                id="staleaaaaaaa",
                category=FactCategory.preference,
                content="stale",
                stale=True,
                stale_reason="outdated",
            ),
        ]
    )
    result = asyncio.run(_call("inspect", format="json", include_stale=True))
    parsed = _structured(result)
    ids = [f["id"] for f in parsed["data"]]
    assert "staleaaaaaaa" in ids
    entry = next(f for f in parsed["data"] if f["id"] == "staleaaaaaaa")
    assert entry["stale"] is True
    assert entry["stale_reason"] == "outdated"
