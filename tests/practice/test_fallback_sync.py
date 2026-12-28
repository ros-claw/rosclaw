"""Tests for FallbackSync."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from rosclaw.practice.storage.fallback_sync import FallbackSync


def test_sync_success_moves_to_archive():
    with tempfile.TemporaryDirectory() as tmp:
        fallback = Path(tmp)
        payload = {"practice_id": "prac_001"}
        (fallback / "prac_001.json").write_text(json.dumps(payload), encoding="utf-8")

        with patch("rosclaw.practice.storage.fallback_sync.requests.post") as mock_post:
            mock_post.return_value.status_code = 200
            mock_post.return_value.content = b""
            sync = FallbackSync(seekdb_url="http://localhost:2881", fallback_dir=fallback)
            summary = sync.sync()

        assert summary["attempted"] == 1
        assert summary["success"] == 1
        assert summary["failed"] == 0
        assert not (fallback / "prac_001.json").exists()
        assert (fallback / "archived" / "prac_001.json").exists()


def test_sync_failure_keeps_file():
    with tempfile.TemporaryDirectory() as tmp:
        fallback = Path(tmp)
        (fallback / "prac_002.json").write_text(
            json.dumps({"practice_id": "prac_002"}), encoding="utf-8"
        )

        with patch("rosclaw.practice.storage.fallback_sync.requests.post") as mock_post:
            mock_post.return_value.status_code = 503
            sync = FallbackSync(seekdb_url="http://localhost:2881", fallback_dir=fallback)
            summary = sync.sync()

        assert summary["attempted"] == 1
        assert summary["success"] == 0
        assert summary["failed"] == 1
        assert (fallback / "prac_002.json").exists()


def test_list_pending():
    with tempfile.TemporaryDirectory() as tmp:
        fallback = Path(tmp)
        (fallback / "a.json").write_text("{}", encoding="utf-8")
        sync = FallbackSync(fallback_dir=fallback)
        assert len(sync.list_pending()) == 1


def test_sync_keeps_changed_file_and_refuses_symlinks(tmp_path):
    from requests import Response

    src = tmp_path / "old.json"
    src.write_text('{"practice_id":"old"}')
    target = tmp_path / "private"
    target.write_text('{"practice_id":"private"}')
    (tmp_path / "link.json").symlink_to(target)
    (tmp_path / "dup.json").write_text('{"practice_id":"a","practice_id":"b"}')
    (tmp_path / "bad.json").write_text('{"practice_id":"bad","reward":NaN}')

    def replace(_url, **kwargs):
        assert kwargs["json"]["data"]["practice_id"] == "old"
        new = tmp_path / "new"
        new.write_text('{"practice_id":"new"}')
        new.replace(src)
        response = Response()
        response.status_code = 201
        response._content = b""
        return response

    with patch("requests.post", side_effect=replace) as post:
        result = FallbackSync(fallback_dir=tmp_path).sync()
    assert post.call_count == 1
    assert result["failed"] == 4 and not result["success"]
    assert src.read_text() == '{"practice_id":"new"}'
    assert (tmp_path / "link.json").is_symlink()
    assert not list((tmp_path / "archived").glob("*.json"))


def test_sync_rejects_redirect_or_unconfirmed_write(tmp_path, caplog):
    source = tmp_path / "old.json"
    content = '{"practice_id":"old"}'
    source.write_text(content)
    sync = FallbackSync(fallback_dir=tmp_path)
    with patch("requests.post") as post:
        for code, body in (
            (301, b""), (307, b""), (202, b""), (200, b'{"error":"private"}'),
            (200, b'{"success":false,"success":true}'), (200, b"<html>login</html>"),
            (201, b'{"success":true,"practice_id":"wrong"}'),
        ):
            post.return_value.status_code = code
            post.return_value.content = body
            report = sync.sync()
            assert report["failed"] == 1 and report["success"] == 0
            assert source.read_text() == content
            assert post.call_args.kwargs["allow_redirects"] is False
        post.side_effect = ConnectionError("private")
        report = sync.sync()
        assert "private" not in str(report) + caplog.text


def test_sync_preserves_existing_archives_and_stable_identity(tmp_path):
    from requests import Response

    path = tmp_path / "old.json"
    path.write_text('{"practice_id":"old"}')
    archive = tmp_path / "archived"
    archive.mkdir()
    (archive / path.name).write_text("earlier")
    result = Response()
    result.status_code, result._content = 200, b'{"success":true}'
    with patch("requests.post", side_effect=[ConnectionError("offline"), result]) as post:
        sync = FallbackSync(fallback_dir=tmp_path)
        assert sync.sync()["failed"] == 1
        assert sync.sync()["success"] == 1
    call, retry = post.call_args_list
    assert call == retry and retry.kwargs["headers"]["Idempotency-Key"]
    assert not path.exists()
    assert (archive / path.name).read_text() == "earlier"
    assert (archive / "old.001.json").read_text() == '{"practice_id":"old"}'


def test_one_sync_owns_each_file_while_awaiting_post(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from requests import Response

    (tmp_path / "one.json").write_text('{"practice_id":"one"}')
    started, resume = Event(), Event()

    def wait(*args, **kwargs):
        started.set()
        assert resume.wait(5)
        result = Response()
        result.status_code, result._content = 204, b""
        return result

    with ThreadPoolExecutor(2) as pool, patch("requests.post", side_effect=wait) as post:
        first = pool.submit(FallbackSync(fallback_dir=tmp_path).sync)
        try:
            assert started.wait(3)
            second = pool.submit(FallbackSync(fallback_dir=tmp_path).sync).result(2)
            assert second["failed"] == 1 and not second["success"]
        finally:
            resume.set()
        assert first.result(3)["success"] == post.call_count == 1


def test_do_not_use_a_symlink_for_archive(tmp_path):
    target = tmp_path / "private"
    target.mkdir()
    (tmp_path / "archived").symlink_to(target, target_is_directory=True)
    event = tmp_path / "one.json"
    event.write_text('{"practice_id":"one"}')
    with patch("requests.post") as post:
        summary = FallbackSync(fallback_dir=tmp_path).sync()
    assert summary["failed"] == 1
    assert event.exists() and not list(target.iterdir()) and not post.called


def test_replacement_during_archive_sync_survives(tmp_path):
    import os

    src = tmp_path / "one.json"
    src.write_text('{"practice_id":"one"}')
    new = tmp_path / "replacement"
    new.write_text('{"practice_id":"two"}')
    archive = tmp_path / "archived"
    fsync = os.fsync

    def replace_when_durable(fd):
        fsync(fd)
        if new.exists() and os.path.samestat(archive.stat(), os.fstat(fd)):
            new.replace(src)

    with patch("requests.post") as post, patch("os.fsync", side_effect=replace_when_durable):
        post.return_value.status_code = 204
        post.return_value.content = b""
        result = FallbackSync(fallback_dir=tmp_path).sync()
        assert post.call_count == 1
        assert src.read_text() == '{"practice_id":"two"}'
        assert result["failed"] == 1
        assert (archive / "one.json").read_text() == '{"practice_id":"one"}'
        assert FallbackSync(fallback_dir=tmp_path).sync()["success"] == 1
        assert post.call_args.kwargs["json"]["data"]["practice_id"] == "two"


def test_fallback_is_bound_to_its_table(tmp_path):
    from rosclaw.practice.storage.fallback_sync import PracticeHTTPWriter

    url = "http://adapter.invalid"
    original = PracticeHTTPWriter(url)
    original.stage(tmp_path, {"practice_id": "one"})
    with patch("requests.post") as post:
        post.return_value.status_code = 204
        post.return_value.content = b""
        wrong = FallbackSync(url, tmp_path, table="other")
        assert wrong.sync()["failed"] == 1
        assert not post.called
        assert FallbackSync(url, tmp_path).sync()["success"] == 1
        assert post.call_count == 1


def test_settlement_interruption_does_not_overwrite_a_later_event(tmp_path):
    import os

    src = tmp_path / "one.json"
    src.write_text('{"practice_id":"one"}')
    sync = FallbackSync(fallback_dir=tmp_path)
    rename = os.rename

    def interrupt(*args, **kwargs):
        rename(*args, **kwargs)
        raise InterruptedError

    with patch("requests.post") as post:
        post.return_value.status_code = 201
        post.return_value.content = b""
        with patch("os.rename", side_effect=interrupt):
            assert sync.sync()["failed"] == 1
        src.write_text('{"practice_id":"two"}')
        assert len(sync.list_pending()) == 2
        assert sync.sync()["success"] == 2
        assert not sync.list_pending()
        assert [call.kwargs["json"]["data"]["practice_id"] for call in post.call_args_list] == [
            "one", "one", "two",
        ]
        assert post.call_args_list[0] == post.call_args_list[1]
