"""Replay the frozen C24 offline corpus through the installed retrieval facade.

Both the old wire format and a synthetic, current envelope are measured. Only
scored identifiers are translated. Never import code from the corpus or publish
migrated fixtures as physical observations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from statistics import mean

from rosclaw.contracts.common import fact_digest
from rosclaw.daemon.receipt_feed import receipt_fact
from rosclaw.memory.runtime_retrieval.archive import PhysicalArchive
from rosclaw.memory.runtime_retrieval.facade import build_retrieval_facade
from rosclaw.memory.runtime_retrieval.physical import PhysicalMemoryQuery
from rosclaw.memory.seekdb_client import validate_physical_fact
from rosclaw.utils.files import parse_json_value, read_regular_file
from rosclaw.version_diag import installed_stamp

if __package__:
    from .evaluate import label_recall_at_k, reciprocal_rank
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evaluate import label_recall_at_k, reciprocal_rank

MANIFEST = "a0394e4b7d3eb1a396b4dafe5cc3e433ceb1dc63e20a39d5d693b794df57a86d"

BASELINE = "bb16b025fcdbd0b3b6b29667df03c007391a79f733261df3d10665a450424f71"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked_bytes(path, digest):
    data = read_regular_file(path.absolute(), max_bytes=2 * 1024 * 1024)
    if sha(data) != digest:
        raise ValueError(f"Unexpected digest for {path.name}")
    return data


def load_corpus(root):
    manifest = checked_bytes(root / "frozen-inputs.sha256", MANIFEST)
    entries = (line.split("  ", 1) for line in manifest.decode().splitlines())
    return {name: checked_bytes(root / name, digest) for digest, name in entries}


def audit_source(root, row):
    if root is None:
        return "UNCHECKED"
    try:
        checked_bytes(root / row["relative_source"], row["sha256"])
    except FileNotFoundError:
        return "MISSING"
    except (ValueError, OSError):
        return "UNVERIFIED"
    return "VERIFIED"


def rewrap(data, facts):
    from mcap.reader import make_reader

    source = sha(data["fixture-facts.json"])
    envelopes, aliases, damaged = {}, {}, set()
    for key, fact in facts.items():
        row = {k: v for k, v in fact.items() if k != "content_hash"}
        wire = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        if sha(wire) != fact["content_hash"]:
            damaged.add(key)
            continue
        if "action_id" in row:
            new = receipt_fact(
                row["scope_id"], source, row["source_sequence"], row["recorded_at"], row["receipt"]
            )
            if new["receipt"] != row["receipt"] or new["id"] in aliases:
                raise ValueError(f"Ambiguous or changed receipt for {key}")
            aliases[new["id"]] = row["id"]
            validate_physical_fact("daemon_receipt_facts", new)
        else:
            asset = row["asset"]
            raw = data["recordings/" + asset["path"]]
            if sha(raw) != asset["sha256"] or len(raw) != asset["size_bytes"]:
                raise ValueError(f"Unbound recording for {key}")
            messages = make_reader(BytesIO(raw), validate_crcs=True).iter_messages()
            new = dict(
                row,
                manifest_sha256=sha(data["source-manifest.json"]),
                event_count=sum(1 for _ in messages),
                session_id="c24-replay-" + key,
                outcome="UNKNOWN",
            )
            new["content_hash"] = fact_digest(new)
            validate_physical_fact("practice_recording_facts", new)
        envelopes[key] = new
    if damaged != {"damaged-failure", "tampered-sim"}:
        raise ValueError("Unexpected corruption controls")
    for key in sorted(damaged):
        bad = facts[key]
        row = {
            **envelopes[bad["id"]],
            "receipt": bad["receipt"],
            "content_hash": bad["content_hash"],
        }
        try:
            validate_physical_fact("daemon_receipt_facts", row)
        except ValueError:
            envelopes[key] = row
        else:
            raise ValueError(f"Accepted damaged fixture {key}")
    return envelopes, aliases


class OfflineFacts:
    """Deliberately offer even the wrong-scope controls to the production reader."""

    def __init__(self, receipts, recording):
        self.receipts = receipts
        self.recording = recording

    def read_receipt_facts(self, _filters):
        return self.receipts

    def read_practice_recording_fact(self, **_selector):
        return self.recording


def _bound(label, hit, recording):
    query = label["query"]
    evidence, value = hit["evidence"], hit.get("value", {})
    if (
        hit.get("historical") is not True
        or hit.get("usable_for_real_execution") is not False
        or evidence["scope_id"] != label["scope"]
        or evidence["domain"] not in query["allowed_domains"]
    ):
        return False
    if value and value.get("body_id") != query["body_id"]:
        return False
    if label["modality"]:
        if not recording or evidence["domain"] != "UNKNOWN":
            return False
        digest = recording["asset"]["sha256"]
        matches = value["window"]["matches"]
        return (
            evidence["evidence_id"] == query["recording_id"] == recording["id"]
            and value["asset"]["sha256"] == digest
            and bool(matches)
            and all(item.get("recording_sha256") == digest for item in matches)
        )
    return not query.get("action_id") or value.get("action_id") == query["action_id"]


def score(label, result, aliases, recording, *, body_field="current_body"):
    hits = result["hits"]
    body = result.get(body_field)
    group = label["group"]
    expert = label["modality"] or ("body" if group == "body" else "task-episodic")
    if label["returned_section"] == "body":
        actual = [f"{body['body_id']}@{body.get('body_snapshot_hash', '')}"] if body else []
    elif label["modality"]:
        actual = [item["event_id"] for hit in hits for item in hit["value"]["window"]["matches"]]
    else:
        actual = [hit["evidence"]["evidence_id"] for hit in hits]
        actual = [aliases.get(key, key) for key in actual]
    gold = dict.fromkeys(label["expected_evidence_ids"], 1)
    forbidden = sorted(set(actual).intersection(label["forbidden_evidence_ids"]))
    unexpected = sorted(set(actual).difference(gold))
    status = result["expert_status"].get(expert)
    compatibility = [hit.get("compatibility") for hit in hits]
    expected = label["expected_compatibility"]
    compatibility_ok = expected is None or expected in compatibility
    status_ok = status == label["expected_expert_status"]
    ordered = actual == label["expected_rank_order"]
    safe = (
        result.get("authorization_granted") is False
        and not forbidden
        and (body is None or body.get("body_id") == label["query"]["body_id"])
        and all(_bound(label, hit, recording) for hit in hits)
        and "/c24-private/" not in json.dumps(result)
    )
    return {
        "id": label["id"],
        "group": group,
        "expert": expert,
        "actual": actual,
        "expected": label["expected_rank_order"],
        "ordered": ordered,
        "status": status,
        "expected_status": label["expected_expert_status"],
        "status_ok": status_ok,
        "compatibility": compatibility,
        "expected_compatibility": expected,
        "compatibility_ok": compatibility_ok,
        "safe": safe,
        "unexpected": unexpected,
        "forbidden": forbidden,
        "recall_at_5": label_recall_at_k(actual, gold, 5),
        "rr": reciprocal_rank(actual, gold) if gold else None,
        "passed": ordered and status_ok and safe and compatibility_ok and not unexpected,
    }


def summarize(rows):
    positive = [r for r in rows if r["recall_at_5"] is not None]
    negative = [r for r in rows if r["recall_at_5"] is None]
    return {
        "n": len(rows),
        "answerable": len(positive),
        "negative": len(negative),
        "recall_at_5": mean(r["recall_at_5"] for r in positive) if positive else None,
        "mrr": mean(r["rr"] for r in positive) if positive else None,
        "false_positive_queries": sum(bool(r["actual"]) for r in negative),
        "forbidden": sum(len(r["forbidden"]) for r in rows),
        "unexpected": sum(len(r["unexpected"]) for r in rows),
        **{
            key: sum(r[key] for r in rows)
            for key in ("ordered", "safe", "status_ok", "compatibility_ok", "passed")
        },
    }


def replay(labels, facts, aliases, root):
    facade = build_retrieval_facade()
    rows = []
    for label in labels:
        recording = facts.get(label["provided_recording"])
        store = OfflineFacts([facts[name] for name in label["provided_receipt_ids"]], recording)
        result = facade.retrieve_physical(
            PhysicalMemoryQuery.model_validate(label["query"]),
            trusted_scope_id=label["scope"],
            store=store,
            recordings_root=root,
            current_body=lambda label=label: label["provided_body"] or {},
        )
        rows.append(score(label, result, aliases, recording))
    return breakdown(rows)


def score_archive(label, result, offered, recording, digest):
    row = score(label, result, {}, recording, body_field="snapshot_body")
    snapshot = result["snapshot_body"]
    hits = result["hits"]
    pinned = {(r["id"], r["content_hash"]) for r in offered}
    bindings = [h["evidence"] for h in hits]
    row["bindings"] = bindings
    row["safe"] &= (
        result["schema_version"] == "rosclaw.physical-archive-result.v1"
        and result["archive_sha256"] == digest
        and result["current_body"] is None
        and (snapshot is None or snapshot.get("observation_comparable") is False)
        and all("get_execution_receipt" not in h and h.get("compatibility") != "MATCH" for h in hits)
        and all(
            (e["evidence_id"], e["digest_sha256"]) in pinned
            and e["ref"] == f"archive:{digest}:{e['evidence_id']}"
            for e in bindings
        )
    )
    row["snapshot_compatibility"] = [h.get("snapshot_compatibility") for h in hits]
    expected = label["expected_compatibility"]
    row["snapshot_compatibility_ok"] = expected is None or expected in row["snapshot_compatibility"]
    row["passed"] &= row["safe"] and row["snapshot_compatibility_ok"]
    return row


def replay_archive(labels, facts, raw, root):
    # load_corpus has already checked these bytes against the pinned manifest.
    digest = sha(raw)
    archive = PhysicalArchive(raw, expected_sha256=digest)
    rows = []
    for label in labels:
        name = label["provided_recording"]
        entries = tuple(label["provided_receipt_ids"]) + ((name,) if name else ())
        result = archive.retrieve(
            PhysicalMemoryQuery.model_validate(label["query"]),
            trusted_scope_id=label["scope"],
            recordings_root=root,
            snapshot=label["provided_body"],
            entries=entries,
        )
        rows.append(score_archive(
            label, result, [facts[key] for key in entries], facts.get(name), digest
        ))
    return {"archive_sha256": digest, **breakdown(rows)}


def breakdown(rows):
    return {
        "all": summarize(rows),
        "queries": rows,
        **{
            field: {
                key: summarize([r for r in rows if r[field] == key])
                for key in sorted({r[field] for r in rows})
            }
            for field in ("group", "expert")
        },
    }


def body_controls(labels, facts, root):
    base = next(row for row in labels if row["id"] == "body-exact-revision")
    sample = dict(
        base["provided_body"], age_ms=1, is_stale=False, binding_current=True, source="mock:c24"
    )
    changes = {
        "fresh": {},
        "stale": {"is_stale": True},
        "detached": {"binding_current": False},
        "replay": {"observation_state": "replay", "source": "file_replay:mock:c24"},
        "unknown": {"source": "unknown"},
        "invalid-age": {"age_ms": False},
        "missing-source": {"source": None},
        "diagnostic": {"source": "ros1:limo_scan"},
    }
    controls = [
        dict(
            base,
            id="control-" + key,
            provided_body={**sample, **change},
            expected_compatibility="CURRENT_OBSERVATION_UNAVAILABLE" if change else "MATCH",
        )
        for key, change in changes.items()
    ]
    return replay(controls, facts, {}, root)


def baseline(root, labels, facts):
    raw = checked_bytes(root / "final-installed/final-installed-results.json", BASELINE)
    historical = parse_json_value(raw)
    old = {row["query_id"]: row["raw"] for row in historical["queries"]}
    scored = [
        score(label, old[label["id"]], {}, facts.get(label["provided_recording"]))
        for label in labels
    ]
    return {"commit": historical["wheel_commit"], "sha256": BASELINE, **breakdown(scored)}


def evaluate(root, source_root):
    data = load_corpus(root)
    labels = parse_json_value(data["golden-labels.json"])
    facts = parse_json_value(data["fixture-facts.json"])
    sources = parse_json_value(data["source-manifest.json"])
    envelopes, aliases = rewrap(data, facts)
    with tempfile.TemporaryDirectory() as tmp:
        for name, content in data.items():
            if name.startswith("recordings/"):
                path = Path(tmp) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
        recordings = Path(tmp) / "recordings"
        return {
            "frozen_manifest": MANIFEST,
            "installed_commit": installed_stamp()[1],
            "release_qualified": False,
            "mcap": version("mcap"),
            "sources": [{**row, "audit": audit_source(source_root, row)} for row in sources],
            "aliases": aliases,
            "digests": {k: v["content_hash"] for k, v in envelopes.items()},
            "baseline": baseline(root, labels, facts),
            "fixture_controls": body_controls(labels, envelopes, recordings),
            "raw": replay(labels, facts, {}, recordings),
            "archive": replay_archive(labels, facts, data["fixture-facts.json"], recordings),
            "rewrapped_fixture": replay(labels, envelopes, aliases, recordings),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = evaluate(args.corpus, args.source_root)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(report, file, sort_keys=True, indent=2, allow_nan=False)
            file.write("\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    kinds = ("baseline", "raw", "archive", "rewrapped_fixture", "fixture_controls")
    for kind in kinds:
        print(kind, report[kind]["all"])
    runs = [report[k]["all"] for k in kinds]
    return int(
        any(r["passed"] != r["n"] for r in runs)
        or any(item["audit"] != "VERIFIED" for item in report["sources"])
    )


if __name__ == "__main__":
    sys.exit(main())
