"""Tests for git-backed sync of the Engram data directory.

These tests stand up a local bare repository on the filesystem and exercise
the full ``engram sync`` code path: pull-rebase-push, conflict-free append
merges across two machines, error handling for missing remote / missing git,
and the ``.engram-sync-state`` artifact.

Skip the entire module if ``git`` is not on PATH — we shell out rather than
embed a library, and the system git is the only required dependency.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from engram.core.models import Fact, FactCategory
from engram.storage.store import FactStore
from engram.storage.sync import SYNC_STATE_FILENAME, SyncError, read_sync_state, sync

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git binary not available")


def _git(*args: str, cwd: Path) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _make_bare_repo(tmp: Path) -> Path:
    bare = tmp / "remote.git"
    _git("init", "--bare", "-b", "main", str(bare), cwd=tmp)
    return bare


def _init_clone(tmp: Path, name: str, bare: Path) -> Path:
    """Initialize a working clone of ``bare``.

    The first clone seeds the bare remote with an init commit; subsequent
    clones ``git clone`` from the bare remote so all peers share history.
    """
    clone = tmp / name
    # Has the bare remote already been seeded by an earlier clone?
    refs = subprocess.run(
        ["git", "ls-remote", str(bare)],
        capture_output=True,
        text=True,
        check=False,
    )
    already_seeded = bool(refs.stdout.strip())

    if already_seeded:
        _git("clone", "-b", "main", str(bare), str(clone), cwd=tmp)
        _git("config", "user.email", "engram@example.com", cwd=clone)
        _git("config", "user.name", "engram-test", cwd=clone)
        return clone

    clone.mkdir()
    _git("init", "-b", "main", str(clone), cwd=tmp)
    _git("remote", "add", "origin", str(bare), cwd=clone)
    _git("config", "user.email", "engram@example.com", cwd=clone)
    _git("config", "user.name", "engram-test", cwd=clone)
    (clone / "README.md").write_text("engram-test\n")
    _git("add", "README.md", cwd=clone)
    _git("commit", "-m", "init", cwd=clone)
    _git("push", "-u", "origin", "main", cwd=clone)
    return clone


def _commit_all(repo: Path, message: str) -> None:
    _git("add", "-A", cwd=repo)
    _git("commit", "-m", message, cwd=repo)


def test_sync_errors_when_not_a_git_repo(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    with pytest.raises(SyncError) as exc:
        sync(data_dir)
    assert exc.value.code == "not_a_git_repo"


def test_sync_errors_when_no_remote_configured(tmp_path: Path):
    repo = tmp_path / "data"
    repo.mkdir()
    _git("init", "-b", "main", str(repo), cwd=tmp_path)
    _git("config", "user.email", "engram@example.com", cwd=repo)
    _git("config", "user.name", "engram-test", cwd=repo)
    (repo / "seed").write_text("x")
    _git("add", "seed", cwd=repo)
    _git("commit", "-m", "init", cwd=repo)

    with pytest.raises(SyncError) as exc:
        sync(repo)
    assert exc.value.code == "no_remote_configured"


def test_sync_errors_when_git_missing(monkeypatch, tmp_path: Path):
    repo = tmp_path / "data"
    repo.mkdir()

    monkeypatch.setattr("engram.storage.sync.shutil.which", lambda _: None)
    with pytest.raises(SyncError) as exc:
        sync(repo)
    assert exc.value.code == "git_not_found"


@pytest.mark.sync_transport
def test_sync_no_op_when_already_up_to_date(tmp_path: Path):
    bare = _make_bare_repo(tmp_path)
    clone = _init_clone(tmp_path, "alice", bare)

    # First sync writes the managed .gitignore + .gitattributes setup commits.
    first = sync(clone)
    assert first["status"] == "ok"
    assert first["pushed_commits"] >= 1

    # Second sync, with nothing new, is a true no-op.
    second = sync(clone)
    assert second["status"] == "ok"
    assert second["pulled_commits"] == 0
    assert second["pushed_commits"] == 0
    state = read_sync_state(clone)
    assert state is not None
    assert state["status"] == "ok"
    assert (clone / SYNC_STATE_FILENAME).exists()


@pytest.mark.sync_transport
def test_sync_untracks_managed_ignore_patterns(tmp_path: Path):
    from engram.storage.sync import COMPACTION_SENTINEL_FILENAME

    bare = _make_bare_repo(tmp_path)
    clone = _init_clone(tmp_path, "alice", bare)
    ignored_paths = [
        "store.lock",
        SYNC_STATE_FILENAME,
        COMPACTION_SENTINEL_FILENAME,
    ]
    for relative_path in ignored_paths:
        (clone / relative_path).write_text("local-only\n")
    _git("add", *ignored_paths, cwd=clone)
    _git("commit", "-m", "track local state files", cwd=clone)
    (clone / COMPACTION_SENTINEL_FILENAME).unlink()

    result = sync(clone)

    assert result["status"] == "ok"
    assert _git("ls-files", *ignored_paths, cwd=clone) == ""
    assert (clone / "store.lock").read_text() == "local-only\n"


@pytest.mark.sync_transport
def test_managed_setup_commits_only_managed_files(tmp_path: Path):
    from engram.storage.sync import _ensure_managed_repo_setup

    bare = _make_bare_repo(tmp_path)
    clone = _init_clone(tmp_path, "alice", bare)
    (clone / "pending.jsonl").write_text("important user change\n")
    _git("add", "pending.jsonl", cwd=clone)

    changed = _ensure_managed_repo_setup(clone, timeout=5.0)

    assert changed is True
    assert "pending.jsonl" not in _git("ls-tree", "-r", "--name-only", "HEAD", cwd=clone)
    assert _git("status", "--short", "--", "pending.jsonl", cwd=clone) == ("A  pending.jsonl")


@pytest.mark.sync_transport
def test_sync_pushes_local_commits(tmp_path: Path):
    bare = _make_bare_repo(tmp_path)
    clone = _init_clone(tmp_path, "alice", bare)

    # Burn the .gitattributes setup commit first so we measure only the
    # user's actual append.
    sync(clone)

    store = FactStore(data_dir=clone)
    store.append_facts([Fact(id="aaaaaaaaaaaa", category=FactCategory.preference, content="x")])
    _commit_all(clone, "add a fact")

    result = sync(clone)
    assert result["status"] == "ok"
    assert result["pushed_commits"] == 1
    assert result["pulled_commits"] == 0


@pytest.mark.sync_transport
def test_sync_pulls_remote_commits(tmp_path: Path):
    bare = _make_bare_repo(tmp_path)
    alice = _init_clone(tmp_path, "alice", bare)
    bob = _init_clone(tmp_path, "bob", bare)

    # Alice writes a fact and pushes.
    alice_store = FactStore(data_dir=alice)
    alice_store.append_facts(
        [Fact(id="aaaaaaaaaaaa", category=FactCategory.preference, content="hello")]
    )
    _commit_all(alice, "alice fact")
    sync(alice)

    # Bob syncs — should pull Alice's commit (bob has nothing of its own).
    result = sync(bob)
    assert result["status"] == "ok"
    assert result["pulled_commits"] >= 1
    bob_store = FactStore(data_dir=bob)
    assert {f.id for f in bob_store.load_facts()} == {"aaaaaaaaaaaa"}


@pytest.mark.sync_transport
def test_sync_two_machines_disjoint_facts_merge_via_append(tmp_path: Path):
    """Two clones each append a distinct event after a shared starting point;
    after both sync, both materialize the union of facts via git's line-level
    three-way merge of the append-only event log.

    The realistic precondition this test mirrors: machine A initializes the
    store and pushes the first ``facts.jsonl``. Machine B clones the repo
    (so ``facts.jsonl`` already exists). Both then append independently and
    sync. Concurrent *creation* of ``facts.jsonl`` from an empty base is a
    separate "both added" git case handled by enabling ``merge=union`` via
    ``.gitattributes`` in the data dir — covered in the docs setup steps.
    """
    bare = _make_bare_repo(tmp_path)
    alice = _init_clone(tmp_path, "alice", bare)

    # Alice initializes the event log and pushes — this is the shared starting
    # point both peers diverge from.
    alice_store = FactStore(data_dir=alice)
    alice_store.append_facts(
        [Fact(id="000000000000", category=FactCategory.preference, content="seed")]
    )
    _commit_all(alice, "alice seed event")
    sync(alice)

    # Bob clones from the bare remote AFTER alice's seed push — so bob already
    # has alice's ``facts.jsonl`` when he starts.
    bob = _init_clone(tmp_path, "bob", bare)

    # Alice appends another event + pushes.
    alice_store.append_facts(
        [Fact(id="aaaaaaaaaaaa", category=FactCategory.preference, content="alice")]
    )
    _commit_all(alice, "alice fact")
    sync(alice)

    # Bob appends independently, then syncs (pulls + rebases + pushes).
    bob_store = FactStore(data_dir=bob)
    bob_store.append_facts(
        [Fact(id="bbbbbbbbbbbb", category=FactCategory.preference, content="bob")]
    )
    _commit_all(bob, "bob fact")
    bob_result = sync(bob)
    assert bob_result["status"] == "ok"
    assert bob_result["pulled_commits"] == 1, "bob's own rebased commit is not a pull"

    # Alice syncs again — picks up bob's pushed commit.
    alice_result = sync(alice)
    assert alice_result["pulled_commits"] >= 1

    expected_ids = {"000000000000", "aaaaaaaaaaaa", "bbbbbbbbbbbb"}
    assert {f.id for f in FactStore(data_dir=alice).load_facts()} == expected_ids
    assert {f.id for f in FactStore(data_dir=bob).load_facts()} == expected_ids


@pytest.mark.sync_transport
def test_sync_state_is_json_and_carries_completed_at(tmp_path: Path):
    bare = _make_bare_repo(tmp_path)
    clone = _init_clone(tmp_path, "alice", bare)
    sync(clone)
    state_path = clone / SYNC_STATE_FILENAME
    payload = json.loads(state_path.read_text())
    assert "completed_at" in payload
    assert payload["status"] == "ok"


@pytest.mark.sync_transport
def test_sync_state_unchanged_on_failure(monkeypatch, tmp_path: Path):
    """If sync fails, a prior sync-state file must be left intact."""
    bare = _make_bare_repo(tmp_path)
    clone = _init_clone(tmp_path, "alice", bare)
    initial = sync(clone)
    state_before = (clone / SYNC_STATE_FILENAME).read_text()

    # Force the next sync to fail by pointing the remote at a bogus URL.
    _git("remote", "set-url", "origin", str(tmp_path / "does-not-exist"), cwd=clone)
    with pytest.raises(SyncError):
        sync(clone, timeout=5.0)

    # Sync state file must not have been overwritten.
    assert (clone / SYNC_STATE_FILENAME).read_text() == state_before
    assert initial["status"] == "ok"


@pytest.mark.sync_transport
def test_sync_skips_when_compaction_sentinel_present(tmp_path: Path):
    from engram.storage.sync import COMPACTION_SENTINEL_FILENAME

    bare = _make_bare_repo(tmp_path)
    clone = _init_clone(tmp_path, "alice", bare)
    (clone / COMPACTION_SENTINEL_FILENAME).write_text("in-progress")
    result = sync(clone)
    assert result["status"] == "skipped"
    assert result["reason"] == "compaction_in_progress"


@pytest.mark.asyncio
@pytest.mark.sync_transport
async def test_auto_sync_loop_runs_sync_on_interval(tmp_path: Path):
    """The loop should call ``sync`` after each interval and surface results
    via ``on_result``.
    """
    import asyncio

    from engram.storage.sync import SyncError, auto_sync_loop

    bare = _make_bare_repo(tmp_path)
    clone = _init_clone(tmp_path, "alice", bare)
    # Burn the setup-commit push first so subsequent syncs are fast no-ops.
    sync(clone)

    calls: list[object] = []
    got_two_results = asyncio.Event()

    def collect(result: object) -> None:
        calls.append(result)
        if len(calls) >= 2:
            got_two_results.set()

    task = asyncio.create_task(auto_sync_loop(clone, interval=0.05, timeout=5.0, on_result=collect))

    try:
        await asyncio.wait_for(got_two_results.wait(), timeout=2.0)
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    assert len(calls) >= 2
    for value in calls:
        assert isinstance(value, (dict, SyncError))


@pytest.mark.asyncio
@pytest.mark.sync_transport
async def test_auto_sync_loop_continues_after_failure(tmp_path: Path, monkeypatch):
    """A sync error mid-loop must not stop the loop."""
    import asyncio

    from engram.storage import sync as sync_module
    from engram.storage.sync import SyncError, auto_sync_loop

    bare = _make_bare_repo(tmp_path)
    clone = _init_clone(tmp_path, "alice", bare)
    sync(clone)  # burn setup-commit push

    call_count = {"n": 0}
    real_sync = sync_module.sync

    def failing_sync(data_dir, *, timeout=30.0, skip_if_compacting=True):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise SyncError(code="injected", message="boom")
        return real_sync(data_dir, timeout=timeout, skip_if_compacting=skip_if_compacting)

    monkeypatch.setattr("engram.storage.sync.sync", failing_sync)

    results: list[object] = []
    seen_failure_and_success = asyncio.Event()

    def collect(result: object) -> None:
        results.append(result)
        if any(isinstance(r, SyncError) for r in results) and any(
            isinstance(r, dict) for r in results
        ):
            seen_failure_and_success.set()

    task = asyncio.create_task(auto_sync_loop(clone, interval=0.1, timeout=5.0, on_result=collect))
    try:
        await asyncio.wait_for(seen_failure_and_success.wait(), timeout=2.0)
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    assert any(isinstance(r, SyncError) for r in results)
    assert any(isinstance(r, dict) for r in results)


@pytest.mark.asyncio
async def test_auto_sync_loop_reports_unexpected_errors(tmp_path: Path, monkeypatch):
    """Unexpected errors should be visible to callers without killing the loop."""
    import asyncio

    from engram.storage.sync import SyncError, auto_sync_loop

    data_dir = tmp_path / "data"
    data_dir.mkdir()

    def broken_sync(data_dir, *, timeout=30.0, skip_if_compacting=True):
        raise RuntimeError("boom")

    monkeypatch.setattr("engram.storage.sync.sync", broken_sync)

    results: list[object] = []
    got_error = asyncio.Event()

    def collect(result: object) -> None:
        results.append(result)
        if isinstance(result, SyncError):
            got_error.set()

    task = asyncio.create_task(
        auto_sync_loop(data_dir, interval=0.01, timeout=5.0, on_result=collect)
    )
    try:
        await asyncio.wait_for(got_error.wait(), timeout=1.0)
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    assert isinstance(results[0], SyncError)
    assert results[0].code == "unexpected"


@pytest.mark.sync_transport
def test_managed_block_gains_newly_managed_lines(tmp_path: Path):
    from engram.storage.sync import GITIGNORE_MARKER, _ensure_managed_repo_setup

    bare = _make_bare_repo(tmp_path)
    clone = _init_clone(tmp_path, "alice", bare)
    # A block written by an older engram, before projects.local.json existed.
    (clone / ".gitignore").write_text(f"{GITIGNORE_MARKER}\n*.lock\n")
    (clone / "projects.local.json").write_text("{}\n")
    _git("add", ".gitignore", "projects.local.json", cwd=clone)
    _git("commit", "-m", "old managed block", cwd=clone)

    assert _ensure_managed_repo_setup(clone, timeout=5.0) is True

    ignored = (clone / ".gitignore").read_text().splitlines()
    assert ignored.count("*.lock") == 1
    assert "projects.local.json" in ignored
    assert _git("ls-files", "projects.local.json", cwd=clone) == ""
    assert "maintenance_state.jsonl merge=union" in (clone / ".gitattributes").read_text()
    assert _ensure_managed_repo_setup(clone, timeout=5.0) is False


@pytest.mark.sync_transport
def test_failed_rebase_restores_the_local_snapshot(tmp_path: Path):
    bare = _make_bare_repo(tmp_path)
    alice = _init_clone(tmp_path, "alice", bare)
    sync(alice)
    bob = _init_clone(tmp_path, "bob", bare)
    for clone, pattern in ((alice, "alice.tmp"), (bob, "bob.tmp")):
        with (clone / ".gitignore").open("a") as ignore:
            ignore.write(f"{pattern}\n")
        _commit_all(clone, "custom ignore")
    sync(alice)
    store = FactStore(data_dir=bob)
    store.append_facts([Fact(id="local", category=FactCategory.preference, content="bob only")])

    with pytest.raises(SyncError) as exc:
        sync(bob)

    assert exc.value.code == "git_pull_failed"
    assert _git("symbolic-ref", "--short", "HEAD", cwd=bob) == "main"
    assert [fact.id for fact in store.load_facts()] == ["local"]


def test_git_timeout_is_a_sync_error(tmp_path: Path, monkeypatch):
    def hang(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", hang)
    (tmp_path / ".git").mkdir()

    with pytest.raises(SyncError) as exc:
        sync(tmp_path, timeout=2)

    assert exc.value.code == "git_timeout"
