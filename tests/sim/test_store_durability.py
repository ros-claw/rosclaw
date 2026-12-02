"""Local filesystem publication barriers for immutable simulation objects."""

from __future__ import annotations

import os
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from rosclaw.sim.refs import make_ref
from rosclaw.sim.store import SimStore


def test_ack_syncs_file_before_replace_and_partition_after(tmp_path, monkeypatch):
    store = SimStore(tmp_path)
    events = []
    fsync, replace = os.fsync, os.replace

    def observe_sync(fd):
        kind = "directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"
        events.append(kind)
        fsync(fd)

    def observe_replace(source, target):
        events.append("replace")
        replace(source, target)

    monkeypatch.setattr(os, "fsync", observe_sync)
    monkeypatch.setattr(os, "replace", observe_replace)
    ref = store.put("models", {"model": "valid"})

    assert events[-3:] == ["file", "replace", "directory"]
    assert store.get(ref) == {"model": "valid"}


@pytest.mark.parametrize("failure", ["file", "directory"])
def test_failed_sync_is_not_acknowledged_and_retry_syncs_same_object(
    tmp_path, monkeypatch, failure
):
    store = SimStore(tmp_path)
    partition = store.root / "traces"
    partition.mkdir(parents=True)
    payload = b"diagnostic simulation data"
    fsync = os.fsync
    identity = partition.stat()

    def kind(fd):
        info = os.fstat(fd)
        if (info.st_dev, info.st_ino) == (identity.st_dev, identity.st_ino):
            return "directory"
        return "other" if stat.S_ISDIR(info.st_mode) else "file"

    def fail_selected(fd):
        if kind(fd) == failure:
            raise OSError("injected sync failure")
        fsync(fd)

    with monkeypatch.context() as patches:
        patches.setattr(os, "fsync", fail_selected)
        with pytest.raises(OSError, match="injected sync failure"):
            store.put("traces", payload)

    assert not list(partition.glob(".tmp_*"))
    files = list(partition.glob("simtrc_*.bin"))
    assert len(files) == (1 if failure == "directory" else 0)
    if files:
        assert files[0].read_bytes() == payload
        inode = files[0].stat().st_ino

    def observe_retry(fd):
        events.append(kind(fd))
        fsync(fd)

    events = []
    monkeypatch.setattr(os, "fsync", observe_retry)
    retry = SimStore(tmp_path)
    ref = retry.put("traces", payload)

    assert events[-2:] == ["file", "directory"]
    assert retry.get(ref) == payload
    if files:
        assert retry.resolve(ref).stat().st_ino == inode


def test_concurrent_prefix_collision_does_not_overwrite_published_bytes(tmp_path, monkeypatch):
    from rosclaw.sim import store as module

    ref = make_ref("simmdl", "1" * 64)
    monkeypatch.setattr(module, "make_ref", lambda *_args: ref)
    first_prepared = Event()
    release_first = Event()
    second_started = Event()
    replace = os.replace

    def wait_on_first_replace(source, target):
        if Path(source).read_bytes() == b"first":
            first_prepared.set()
            assert release_first.wait(timeout=5)
        replace(source, target)

    monkeypatch.setattr(os, "replace", wait_on_first_replace)

    def put(payload):
        if payload == b"second":
            second_started.set()
        try:
            return SimStore(tmp_path).put("models", payload)
        except ValueError as exc:
            assert "STORE_IMMUTABLE_VIOLATION" in str(exc)
            return None

    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(put, b"first")
        try:
            assert first_prepared.wait(timeout=5)
            second = workers.submit(put, b"second")
            assert second_started.wait(timeout=5)
            with pytest.raises(TimeoutError):
                second.result(timeout=0.5)
        finally:
            release_first.set()

    assert first.result() == ref
    assert second.result() is None
    assert (tmp_path / "sim" / "models" / f"{ref}.bin").read_bytes() == b"first"
