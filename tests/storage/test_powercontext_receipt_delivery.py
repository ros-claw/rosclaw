from unittest.mock import Mock

import pytest

from rosclaw.storage.outbox import OutboxStore
from rosclaw.storage.pc_receipt_delivery import PowerContextReceiptDelivery, bind_powercontext
from rosclaw.storage.receipt_facts import TARGET, flush_daemon_receipts
from rosclaw_receipts.physical import SOURCE_TYPE, ReceiptLocator

MISSING = (404, {"error": {"code": "source_not_found"}})


@pytest.fixture
def locator():
    return ReceiptLocator(
        body_id="body-a", action_id="action-a", evidence_domain="SHADOW", digest_sha256="a" * 64
    )


def compact_record(locator, scope="pc-a"):
    return {
        "scope_id": scope,
        "source_type": SOURCE_TYPE,
        "source_id": locator.source_id,
        "content": {"payload": {"locator": locator.model_dump(mode="json")}},
        "position": 1,
    }


def record(locator, scope="pc-a"):
    result = compact_record(locator, scope)
    identity = {"name": locator.source_id, "materialization": "captured", "definition_version": "1"}
    body = result["content"]
    body["payload"].update(identity)
    body.update(
        identity,
        source_type=SOURCE_TYPE,
        projections=[
            {
                "key": {"name": SOURCE_TYPE, "version": "1"},
                "value": locator.model_dump(mode="json"),
            }
        ],
    )
    return result


@pytest.mark.parametrize("conflict", [False, True])
@pytest.mark.parametrize("missing", ["projections", "materialization", "payload_name"])
def test_reconciliation_requires_captured_source(locator, conflict, missing):
    incomplete = record(locator)
    content = incomplete["content"]
    if missing == "payload_name":
        del content["payload"]["name"]
    else:
        del content[missing]
    prefix = [MISSING, (409, None)] if conflict else []
    request = Mock(side_effect=[*prefix, (200, incomplete)])
    with pytest.raises(ValueError, match="acknowledgement"):
        PowerContextReceiptDelivery("pc-a", request).deliver(locator.model_dump(mode="json"))
    assert request.call_count == len(prefix) + 1


def test_compact_post_ack_requires_readback_of_same_position(locator):
    payload = locator.model_dump(mode="json")
    for position in (1, 2):
        stored = record(locator) | {"position": position}
        request = Mock(side_effect=[MISSING, (201, compact_record(locator)), (200, stored)])
        delivery = PowerContextReceiptDelivery("pc-a", request)
        if position == 1:
            assert delivery.deliver(payload) == "1"
        else:
            with pytest.raises(ValueError, match="acknowledgement"):
                delivery.deliver(payload)
        first, post, last = request.call_args_list
        assert first == last and post.args[0] == "POST"


def test_full_post_does_not_need_an_extra_read_or_mask_a_conflict(locator):
    payload = locator.model_dump(mode="json")
    request = Mock(side_effect=[MISSING, (201, record(locator))])
    assert PowerContextReceiptDelivery("pc-a", request).deliver(payload) == "1"
    assert request.call_count == 2
    wrong = record(locator)
    wrong["content"]["projections"] = []
    request = Mock(side_effect=[MISSING, (201, wrong)])
    with pytest.raises(ValueError, match="acknowledgement"):
        PowerContextReceiptDelivery("pc-a", request).deliver(payload)
    assert request.call_count == 2


def test_compact_ack_readback_outage_recovers_without_reposting(locator):
    payload = locator.model_dump(mode="json")
    request = Mock(
        side_effect=[
            MISSING,
            (201, compact_record(locator)),
            (503, None),
            (200, record(locator)),
        ]
    )
    delivery = PowerContextReceiptDelivery("pc-a", request)
    with pytest.raises(OSError, match="503"):
        delivery.deliver(payload)
    assert delivery.deliver(payload) == "1"
    assert [item.args[0] for item in request.call_args_list] == ["GET", "POST", "GET", "GET"]


def test_lost_post_ack_recovers_by_exact_get_without_repeat_post(locator):
    request = Mock(side_effect=[MISSING, OSError("lost ACK"), (200, record(locator))])
    delivery = PowerContextReceiptDelivery("pc-a", request)
    payload = locator.model_dump(mode="json")
    with pytest.raises(OSError, match="lost ACK"):
        delivery.deliver(payload)
    assert delivery.deliver(payload) == "1"
    assert [args.args[0] for args in request.call_args_list] == ["GET", "POST", "GET"]
    assert request.call_args.args[1].endswith(f"/{SOURCE_TYPE}/{locator.source_id}")


def test_different_scope_or_locator_cannot_acknowledge(locator):
    mismatch = record(locator)
    mismatch["content"]["projections"] = [{"value": {"body_id": "wrong"}}]
    for report in (record(locator, "other"), record(locator) | {"content": {}}, mismatch):
        request = Mock(return_value=(200, report))
        delivery = PowerContextReceiptDelivery("pc-a", request)
        with pytest.raises(ValueError, match="acknowledgement"):
            delivery.deliver(locator.model_dump(mode="json"))
        request.assert_called_once()


def test_destination_binding_persists_and_rejects_scope_remapping(tmp_path):
    queue = tmp_path / "queue.sqlite"
    sock = tmp_path / "pc.sock"
    bind_powercontext(queue, sock, "pc-a", "site-a")
    bind_powercontext(queue, sock, "pc-a", "site-a")
    for local, remote in (("site-a", "different"), ("site-b", "pc-a")):
        with pytest.raises(ValueError, match="another PowerContext destination"):
            bind_powercontext(queue, sock, remote, local)


def test_only_committed_facts_enqueue_a_source(tmp_path, locator):
    queue = OutboxStore(str(tmp_path / "outbox.sqlite"))
    pc_queue = OutboxStore(str(tmp_path / "powercontext.sqlite"))
    store = Mock()
    store.write_receipt_fact.side_effect = OSError("SQL offline")
    fact = {
        "id": "id-a",
        "scope_id": "site-a",
        "body_id": locator.body_id,
        "action_id": locator.action_id,
        "evidence_domain": str(locator.evidence_domain),
        "content_hash": locator.digest_sha256,
    }
    queue.enqueue(TARGET, fact, idempotency_key="id-a")
    flush_daemon_receipts(queue, store, powercontext=(pc_queue, "site-a"))
    assert queue.stats()["total"] == 1 and queue.stats()["retry"] == 1
    assert pc_queue.stats()["total"] == 0

    other_queue = OutboxStore(str(tmp_path / "other.sqlite"))
    store.write_receipt_fact.side_effect = None
    other_queue.enqueue(TARGET, fact, idempotency_key="id-a")
    flush_daemon_receipts(other_queue, store, powercontext=(pc_queue, "site-a"))
    assert other_queue.stats()["delivered"] == 1
    [job] = pc_queue.claim(owner="test")
    assert job.target == "powercontext_receipt_sources"
    assert job.payload == locator.model_dump(mode="json")


def test_forged_outbox_key_cannot_publish_a_different_locator(locator):
    request = Mock(return_value=(200, record(locator)))
    payload = locator.model_dump(mode="json") | {"idempotency_key": "wrong"}
    with pytest.raises(ValueError, match="idempotency"):
        PowerContextReceiptDelivery("pc-a", request).deliver(payload)
    request.assert_not_called()


def test_fact_delivery_keeps_diagnostics_out_of_logs_and_queue(tmp_path, caplog):
    from pymysql.err import OperationalError

    queue = OutboxStore(str(tmp_path / "private"))
    store = Mock()
    try:
        store.write_receipt_fact.side_effect = OperationalError(1045, "private CANARY")
        queue.enqueue(TARGET, {"id": "one"}, idempotency_key="one")
        flush_daemon_receipts(queue, store)
        assert "CANARY" not in caplog.text and "1045" in caplog.text
        store.write_receipt_fact.side_effect = ValueError("IDEMPOTENCY_CONFLICT: CANARY")
        queue.enqueue(TARGET, {"id": "two"}, idempotency_key="two")
        flush_daemon_receipts(queue, store)
        assert "IDEMPOTENCY_CONFLICT" in queue.dead_letters()[0].error_log
        assert "CANARY" not in caplog.text
    finally:
        queue.close()
    assert all(b"CANARY" not in file.read_bytes() for file in tmp_path.iterdir() if file.is_file())


def test_sql_outage_survives_ten_attempts_and_restart(tmp_path, monkeypatch):
    import time

    from pymysql.err import OperationalError

    now = 1000.0
    monkeypatch.setattr(time, "time", lambda: now)
    queue = OutboxStore(str(tmp_path / "sql"))
    store = Mock()
    store.write_receipt_fact.side_effect = OperationalError(2013, "SQL timeout")
    job = queue.enqueue(TARGET, {"id": "one"}, idempotency_key="one")
    for attempt in range(1, 13):
        stats = flush_daemon_receipts(queue, store)
        assert stats["retry"] == 1 and stats["dead_letters"] == 0
        [row] = queue.records()
        assert row.retry_count == attempt
        assert row.next_retry_at == now + min(2**attempt, 300)
        queue.close()
        now = row.next_retry_at
    store.write_receipt_fact.side_effect = None
    stats = flush_daemon_receipts(queue, store)
    assert stats["delivered"] == 1 and stats["failed"] == stats["total"] == 0
    assert queue.records()[0].id == job
    assert store.write_receipt_fact.call_count == 13
    queue.close()


def test_sql_scope_conflict_is_quarantined_before_commit(tmp_path):
    queue = OutboxStore(str(tmp_path / "sql"))
    pc = OutboxStore(str(tmp_path / "pc"))
    store = Mock()
    queue.enqueue(TARGET, {"id": "one", "scope_id": "other"}, idempotency_key="one")
    stats = flush_daemon_receipts(queue, store, powercontext=(pc, "site-a"))
    assert stats["dead_letters"] == 1 and stats["retry"] == 0
    store.write_receipt_fact.assert_not_called()
    assert not pc.records()


@pytest.mark.parametrize("status", [408, 424, 429, 500, 502, 503, 504])
def test_retryable_source_status_is_an_outage(locator, status):
    request = Mock(return_value=(status, None))
    with pytest.raises(OSError, match=str(status)):
        PowerContextReceiptDelivery("pc-a", request).deliver(locator.model_dump(mode="json"))
    request.assert_called_once()


def test_concurrent_creation_must_reconcile_the_exact_source(locator):
    request = Mock(side_effect=[MISSING, (409, None), (200, record(locator))])
    delivery = PowerContextReceiptDelivery("pc-a", request)
    assert delivery.deliver(locator.model_dump(mode="json")) == "1"
    first, post, last = request.call_args_list
    assert first == last and first.args[0] == "GET" and post.args[0] == "POST"


def test_operator_reviews_and_requeues_only_one_bound_source(tmp_path, locator, capsys):
    import json

    from rosclaw.entrypoint import _dispatch
    from rosclaw.storage.pc_receipt_delivery import TARGET as PC_TARGET

    path = tmp_path / "queues" / "pc"
    path.parent.mkdir(mode=0o700)
    queue = OutboxStore(str(path))
    job = queue.enqueue(
        PC_TARGET, locator.model_dump(mode="json"), idempotency_key=locator.source_id
    )
    queue.mark_failed(job, "private diagnostics", max_retries=1)
    queue.close()
    command = ["db", "fact-outbox", "--outbox", str(path)]
    before = path.read_bytes()
    assert _dispatch(command) == 0
    output = capsys.readouterr().out
    assert "private" not in output and locator.action_id not in output
    report = json.loads(output)
    assert report["quarantined"][0]["id"] == job
    assert report["quarantined"][0]["idempotency_key"] == locator.source_id
    assert report["outbox"]["dead_letters"] == 1
    assert path.read_bytes() == before
    retry = [*command, "--requeue", job]
    assert _dispatch(retry) == 1
    assert "binding" in capsys.readouterr().err
    bind_powercontext(path, tmp_path / "pc.sock", "pc-a", "site-a")
    assert _dispatch(retry) == 0
    assert json.loads(capsys.readouterr().out)["requeued"] == job
    assert _dispatch(retry) == 1
    [row] = queue.pending()
    assert (
        row.payload == locator.model_dump(mode="json") and row.idempotency_key == locator.source_id
    )
    queue.close()


def test_operator_cannot_requeue_damaged_content(tmp_path, capsys):
    import sqlite3

    from rosclaw.entrypoint import _dispatch
    from rosclaw.storage.fact_delivery import bind_sql_destination

    path = tmp_path / "outbox"
    queue = OutboxStore(str(path))
    job = queue.enqueue(TARGET, {"id": "one"}, idempotency_key="one")
    queue.mark_failed(job, "failed", max_retries=1)
    queue.close()
    bind_sql_destination(path, "seekdb://user@localhost/db")
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE outbox_dead_letters SET payload_json='{}'")
    assert _dispatch(["db", "fact-outbox", "--outbox", str(path), "--requeue", job]) == 1
    assert "checksum" in capsys.readouterr().err
    assert queue.stats()["dead_letters"] == 1 and not queue.records()
    queue.close()


@pytest.mark.parametrize("missing", ["sql", "pc", "destination"])
def test_follower_does_not_skip_missing_state(tmp_path, monkeypatch, capsys, missing):
    from rosclaw.entrypoint import _dispatch
    from rosclaw.storage.fact_delivery import bind_sql_destination, destination_binding

    sql = tmp_path / "sql"
    pc = tmp_path / "sql.powercontext"
    sock = tmp_path / "pc.sock"
    url = "seekdb://writer@localhost/robot"
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", url)
    bind_sql_destination(sql, url)
    bind_powercontext(pc, sock, "pc-a", "site-a")
    for path in (sql, pc):
        queue = OutboxStore(str(path))
        queue.connect()
        queue.close()
    (tmp_path / "sql.receipt-cursor").write_text("{}")
    lost = {"sql": sql, "pc": pc, "destination": destination_binding(pc)}[missing]
    lost.unlink()
    assert (
        _dispatch(
            [
                "db",
                "receipt-facts",
                "--feed",
                str(tmp_path / "feed"),
                "--feed-owner-uid",
                "0",
                "--follow",
                "--scope",
                "site-a",
                "--outbox",
                str(sql),
                "--powercontext-scope",
                "pc-a",
                "--powercontext-socket",
                str(sock),
            ]
        )
        == 1
    )
    assert "incomplete" in capsys.readouterr().err
    assert not lost.exists()


def test_source_transient_outage_then_permanent_mismatch(tmp_path, monkeypatch, locator):
    import time

    from rosclaw.storage.fact_delivery import fact_retry_limit
    from rosclaw.storage.outbox import OutboxWorker
    from rosclaw.storage.pc_receipt_delivery import TARGET as PC_TARGET

    now = 1000.0
    monkeypatch.setattr(time, "time", lambda: now)
    queue = OutboxStore(str(tmp_path / "pc"))
    job = queue.enqueue(
        PC_TARGET, locator.model_dump(mode="json"), idempotency_key=locator.source_id
    )
    request = Mock(side_effect=[(424, None)] * 12 + [(200, record(locator, "wrong"))])
    delivery = PowerContextReceiptDelivery("pc-a", request)
    worker = OutboxWorker(queue, deliver=delivery.deliver, retry_limit=fact_retry_limit)
    for _ in range(12):
        assert worker.flush() == 1
        assert queue.stats()["retry"] == 1
        now += 300
    assert worker.flush() == 1
    assert queue.dead_letters()[0].id == job
    assert queue.stats()["total"] == queue.stats()["delivered"] == 0
    assert request.call_count == 13
    queue.close()


@pytest.mark.parametrize("scope", ["..", "pc/other", "scope?", "a" * 161, "pc a"])
def test_writer_rejects_unreadable_scope_before_queue_binding(tmp_path, scope):
    with pytest.raises(ValueError, match="scope"):
        bind_powercontext(tmp_path / "queue", tmp_path / "pc.sock", scope, "site-a")
    with pytest.raises(ValueError, match="scope"):
        PowerContextReceiptDelivery(scope, Mock())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("field", ["name", "source_type", "payload_name"])
def test_source_cannot_acknowledge_contradictory_content_identity(locator, field):
    result = record(locator)
    if field == "payload_name":
        result["content"]["payload"]["name"] = "unrelated"
    else:
        result["content"][field] = "unrelated"
    request = Mock(return_value=(200, result))
    with pytest.raises(ValueError, match="acknowledgement"):
        PowerContextReceiptDelivery("pc-a", request).deliver(locator.model_dump(mode="json"))
    request.assert_called_once()


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        ("absent", None),
        ("already_created", None),
        ("wrong_scope", ValueError),
        ("untyped", ValueError),
        ("duplicate", ValueError),
        ("truncated", OSError),
        ("oversize", ValueError),
        ("encoding", ValueError),
        ("outage", OSError),
    ],
)
def test_socket_writer_checks_missing_source_before_post(tmp_path, locator, fault, expected):
    import json
    import socketserver
    import threading
    from contextlib import suppress
    from http.server import BaseHTTPRequestHandler

    from rosclaw.storage.pc_receipt_delivery import open_powercontext

    pytest.importorskip("httpx2")
    requests = []
    endpoint = tmp_path / "pc.sock"
    success = json.dumps(record(locator)).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, status, data):
            requests.append((self.command, self.path))
            self.send_response(status)
            if fault == "encoding":
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(data) + (fault == "truncated")))
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(data)

        def do_GET(self):
            if len(requests) == 2:
                self.respond(200, success)
                return
            missing = b'{"error":{"code":"source_not_found","message":"missing","details":null}}'
            data = {
                "wrong_scope": b'{"error":{"code":"scope_not_found"}}',
                "untyped": b"{}",
                "duplicate": b'{"error":{"code":"other","code":"source_not_found"}}',
                "oversize": missing + b" " * 65536,
                "outage": b"unavailable",
            }.get(fault, missing)
            self.respond(503 if fault == "outage" else 404, data)

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            if fault == "already_created":
                self.respond(409, b'{"error":{"code":"source_conflict"}}')
            else:
                self.respond(201, success)

    with socketserver.UnixStreamServer(str(endpoint), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            with open_powercontext(endpoint, "pc-a", "local-writer") as client:
                if expected:
                    with pytest.raises(expected):
                        client.deliver(locator.model_dump(mode="json"))
                else:
                    assert client.deliver(locator.model_dump(mode="json")) == "1"
        finally:
            server.shutdown()
            thread.join()
    base = "/v1/scopes/pc-a/sources"
    exact = ("GET", f"{base}/{SOURCE_TYPE}/{locator.source_id}")
    calls = [exact]
    if not expected:
        calls.append(("POST", base))
    if fault == "already_created":
        calls.append(exact)
    assert requests == calls
