"""Exercise durable store writes through public recovery and mutation paths."""

import json
import os
from pathlib import Path

import pytest

from engram.core.models import Fact, FactCategory, MemoryCandidate
from engram.storage.store import FactStore


def _populated_store(tmp_path: Path) -> FactStore:
    store = FactStore(tmp_path)
    store.append_facts([Fact(id="fact", category=FactCategory.preference, content="Fact")])
    store.append_candidates(
        [MemoryCandidate(id="candidate", category=FactCategory.preference, content="Candidate")]
    )
    return store


@pytest.mark.parametrize("filename", ["facts.jsonl", "candidates.jsonl"])
def test_repair_fsyncs_before_replace_and_preserves_valid_rows(tmp_path, monkeypatch, filename):
    store = _populated_store(tmp_path)
    path = tmp_path / filename
    valid = path.read_bytes()
    path.write_bytes(valid + b"not json\n")
    calls: list[str] = []
    fsync, replace = os.fsync, os.replace

    def tracking_fsync(fd: int) -> None:
        calls.append("fsync")
        fsync(fd)

    def tracking_replace(src, dst) -> None:
        calls.append("replace")
        replace(src, dst)

    monkeypatch.setattr(os, "fsync", tracking_fsync)
    monkeypatch.setattr(os, "replace", tracking_replace)
    result = store.repair()
    assert result["facts_corrupt" if filename == "facts.jsonl" else "candidates_corrupt"] == 1
    assert calls == ["fsync", "replace"]
    assert [json.loads(row) for row in path.read_text().splitlines()] == [
        json.loads(row) for row in valid.decode().splitlines()
    ]
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("filename", ["facts.jsonl", "candidates.jsonl"])
@pytest.mark.parametrize("failure", ["fsync", "replace"])
def test_failed_repair_preserves_original_and_removes_temporary_file(
    tmp_path, monkeypatch, filename, failure
):
    store = _populated_store(tmp_path)
    path = tmp_path / filename
    original = path.read_bytes() + b"not json\n"
    path.write_bytes(original)

    def fail(*_args) -> None:
        raise OSError("Injected persistence failure")

    monkeypatch.setattr(os, failure, fail)
    with pytest.raises(OSError, match="Injected persistence failure"):
        store.repair()
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("filename", ["facts.jsonl", "candidates.jsonl", "transactions.jsonl"])
def test_durable_append_repairs_missing_newline_and_syncs_file(tmp_path, monkeypatch, filename):
    store = _populated_store(tmp_path)
    store.approve_candidates(["candidate"])
    if filename == "transactions.jsonl":
        store.append_candidates(
            [MemoryCandidate(id="next", category=FactCategory.preference, content="Next")]
        )
    path = tmp_path / filename
    original = path.read_bytes().rstrip(b"\n")
    path.write_bytes(original)
    stat = path.stat()
    fsync_calls = 0
    original_fsync = os.fsync

    def tracking_fsync(fd: int) -> None:
        nonlocal fsync_calls
        file_stat = os.fstat(fd)
        if (file_stat.st_dev, file_stat.st_ino) == (stat.st_dev, stat.st_ino):
            fsync_calls += 1
        original_fsync(fd)

    monkeypatch.setattr(os, "fsync", tracking_fsync)
    if filename == "facts.jsonl":
        store.append_facts([Fact(id="next", category=FactCategory.preference, content="Next")])
    elif filename == "candidates.jsonl":
        store.append_candidates(
            [MemoryCandidate(id="next", category=FactCategory.preference, content="Next")]
        )
    else:
        assert len(store.approve_candidates(["next"])) == 1
    assert fsync_calls == (2 if filename == "transactions.jsonl" else 1)
    assert path.read_bytes().startswith(original + b"\n")
    assert len(path.read_text().splitlines()) > len(original.decode().splitlines())
    for row in path.read_text().splitlines():
        json.loads(row)
