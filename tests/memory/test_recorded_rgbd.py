"""Read historical samples through the same exact context used by the harness."""

import base64
import hashlib
import json
import struct

import pytest

from rosclaw.contracts.physical_memory import PhysicalMemoryQuery
from rosclaw.memory.runtime_retrieval.facade import build_retrieval_facade
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.practice.writers.mcap_writer import McapWriter
from rosclaw.storage.outbox import _canonical_sha256

pytestmark = pytest.mark.skipif(not McapWriter.is_available(), reason="MCAP is optional")
STAMP = 1_800_000_000_000_000_003
CONTEXT = {
    "stream_id": "front",
    "frame_id": "rgb_optical",
    "clock_id": "cam",
    "clock_epoch": 2,
    "tf_revision": "tf1",
    "calibration_revision": "cal1",
    "map_revision": "floor3",
}
RGB = bytes([255, 0, 20, 1, 2, 3, 0, 42, 255, 12, 34, 56])
DEPTH = struct.pack("<4H", 0, 456, 2000, 1250)
DATA = {
    "width": 2,
    "height": 2,
    "rgb8": base64.b64encode(RGB).decode(),
    "depth_16uc1_le": base64.b64encode(DEPTH).decode(),
    "depth_unit_m": 0.001,
    "intrinsics": [2, 4, 0.5, 0.5],
    "rectified": True,
}


class Images:
    def __init__(self, root):
        self.root = root
        self.facts = {}

    def seal(self, frames, practice_id="run", *, event_type="camera.rgbd_frame", **context):
        path = PracticeLayout(self.root).mcap_path(practice_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with McapWriter(path) as writer:
            for idx, payload in enumerate(frames):
                assert writer.write(
                    dict(
                        **(CONTEXT | context),
                        event_id=f"cam-{idx}",
                        timestamp_ns=STAMP + idx,
                        source_timestamp_ns=701 + idx,
                        robot_id="lab",
                        practice_id=practice_id,
                        body_id="cam1",
                        event_type=event_type,
                        payload=payload,
                    )
                )
        identity = {"practice_id": practice_id, "scope_id": "team", "episode_id": practice_id}
        key = _canonical_sha256(identity)
        fact = dict(
            **identity,
            id=key,
            manifest_sha256="c" * 64,
            recorded_at="2026-12-01T12:00:00Z",
            outcome="SUCCESS",
            session_id="s",
            event_count=idx + 1,
            robot_id="lab",
            body_id="cam1",
            evidence_domain="UNKNOWN",
            asset={
                "path": path.relative_to(self.root).as_posix(),
                "media_type": "application/mcap",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size_bytes": path.stat().st_size,
            },
        )
        fact["content_hash"] = _canonical_sha256(fact)
        self.facts[key] = fact
        return key

    def read_practice_recording_fact(self, *, scope_id, fact_id):
        return self.facts.get(fact_id)

    def recent_recordings(self, *, scope_id, body_id, limit, domains):
        assert scope_id == "team" and body_id == "cam1"
        return [f for f in reversed(self.facts.values()) if f["evidence_domain"] in domains][:limit]

    def search(self, selector, **params):
        query = PhysicalMemoryQuery.model_validate(
            {
                "recording_id": next(iter(self.facts)),
                "body_id": "cam1",
                "allowed_domains": ["UNKNOWN"],
                "recording_window": dict(CONTEXT, start_ns=str(STAMP), end_ns=str(STAMP + 10)),
                "recording_search": {"modality": "visual", **selector},
                **params,
            }
        )
        return build_retrieval_facade().retrieve_physical(
            query,
            store=self,
            trusted_scope_id="team",
            recordings_root=self.root,
        )


def _sample(report):
    (hit,) = report["hits"]
    assert not hit["usable_for_real_execution"] and hit["historical"]
    (sample,) = hit["value"]["window"]["matches"]
    return sample


def test_expand_exact_pixels_and_rectified_camera_points(tmp_path):
    db = Images(tmp_path)
    db.seal([DATA, {**DATA, "width": 99}])
    page = db.search({}, recording_window=None, recording_search=None, recording_streams={})
    (stream,) = page["hits"][0]["value"]["recording_streams"]["streams"]
    assert stream["recording_window"]["start_ns"] == str(STAMP)
    report = db.search(
        {"event_id": "cam-0", "pixels_uv": [[0, 1], [0, 0]]},
        recording_window=stream["recording_window"],
    )
    sample = _sample(report)
    assert sample["event_id"] == "cam-0"
    assert sample["rgb8_sha256"] == hashlib.sha256(RGB).hexdigest()
    assert sample["depth_16uc1_le_sha256"] == hashlib.sha256(DEPTH).hexdigest()
    assert sample["pixels"] == [
        {"uv": [0, 1], "rgb8": [0, 42, 255], "depth_raw": 2000, "camera_xyz_m": [-0.5, 0.25, 2.0]},
        {"uv": [0, 0], "rgb8": [255, 0, 20], "depth_raw": 0, "camera_xyz_m": None},
    ]
    assert DATA["rgb8"] not in json.dumps(report)
    assert sample["log_time_ns"] == STAMP
    assert not report["authorization_granted"]
    assert not db.search({"event_id": "cam-0", "pixels_uv": [[0, 1]]}, max_bytes=1024)["hits"]


@pytest.mark.parametrize(
    "change",
    [
        {"depth_unit_m": None},
        {"rectified": False},
        {"intrinsics": [0, 1, 0, 0]},
        {"depth_unit_m": True},
        {"depth_unit_m": 10**350},
        {"intrinsics": [10**350, 4, 0.5, 0.5]},
        {"intrinsics": [False, 4, 0.5, 0.5]},
        {"intrinsics": [1, 1, "0", 0]},
        {"depth_unit_m": -1},
    ],
)
def test_missing_calibration_does_not_create_a_metric_point(tmp_path, change):
    db = Images(tmp_path)
    db.seal([DATA | change])
    sample = _sample(db.search({"event_id": "cam-0", "pixels_uv": [[1, 1]]}))
    assert sample["pixels"] == [
        {"uv": [1, 1], "rgb8": [12, 34, 56], "depth_raw": 1250, "camera_xyz_m": None}
    ]


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"rgb8": None, "rgb_ref": "/private/forbidden.png"}, "RGBD_PLANES_MISSING"),
        ({"depth_16uc1_le": "bad!"}, "RGBD_PLANES_INVALID"),
        ({"width": 3}, "RGBD_PLANES_INVALID"),
        ({"rgb8": "X" * 16}, "RGBD_PIXEL_OUT_OF_BOUNDS"),
    ],
)
def test_missing_or_invalid_planes_abstain_without_dereferencing(tmp_path, change, code):
    db = Images(tmp_path)
    db.seal([DATA | change])
    u = 2 if code.endswith("BOUNDS") else 1
    report = db.search({"event_id": "cam-0", "pixels_uv": [[u, 1]]})
    assert report["status"] == "ABSTAIN" and not report["hits"]
    assert report["expert_status"]["visual"] == code
    assert "private" not in json.dumps(report)
    if "rgb_ref" in change:
        assert _sample(db.search({}))["pixel_data"] == "UNAVAILABLE"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pixels_uv": [[0, 0]]},
        {"pixels_uv": [[True, 0]], "event_id": "cam-0"},
        {"pixels_uv": [[0, 0]] * 65, "event_id": "cam-0"},
        {"pixels_uv": [[0, 0]], "event_id": "cam-0", "modality": "motion-contact"},
    ],
)
def test_only_bounded_samples_of_one_visual_event_are_permitted(kwargs):
    from rosclaw.contracts.physical_memory import RecordingSearch

    with pytest.raises(ValueError):
        RecordingSearch.model_validate({"modality": "visual", **kwargs})


def test_legacy_reference_or_a_pair_of_encoded_planes_required():
    from rosclaw.practice.schemas import RGBDFramePayload

    base = {
        "camera_id": "cam",
        "width": 2,
        "height": 2,
        "rgb_encoding": "rgb8",
        "depth_encoding": "16UC1",
    }
    assert RGBDFramePayload(**base, rgb_ref="asset-1").rgb_ref == "asset-1"
    assert RGBDFramePayload(**(base | DATA)).rgb8 == DATA["rgb8"]
    for patch in (
        {},
        {"rgb8": DATA["rgb8"]},
        {"rectified": "true", "rgb_ref": "a"},
        DATA | {"rgb_encoding": "png"},
        DATA | {"depth_unit_m": True},
        DATA | {"intrinsics": [True, 2, 0, 0]},
        DATA | {"rgb8": "broken"},
    ):
        with pytest.raises(ValueError):
            RGBDFramePayload(**(base | patch))


def _detection(label="orange cone", confidence=0.84, index=0):
    return {
        "units": "normalized_xyxy",
        "request_digest": "1" * 64,
        "scope": {
            "body_revision": "rev1",
            "world_revision": "dock",
            "frame_id": "rgb_optical",
            "calibration_revision": "cal1",
        },
        "capture_timestamp_ns": 701 + index,
        "issued_at_ns": 720,
        "valid_until_ns": 725,
        "regions": [{"label": label, "confidence": confidence, "box": [0.1, 0.2, 0.5, 0.7]}],
        "provenance": {
            "image": {
                "width": 2,
                "height": 2,
                "rgb8_sha256": hashlib.sha256(RGB).hexdigest(),
                "sha256": "a" * 64,
            },
            "response_sha256": "b" * 64,
            "provider_manifest_sha256": "c" * 64,
            "model": {
                "id": "small-detector",
                "version": "v1",
                "artifact_sha256": "d" * 64,
                "framework": "test",
                "device": "cpu",
            },
            "robot_pack": None,
            "worker_revision": "cpu1",
            "ood_status": "unknown",
        },
    }


def _annotated(**kwargs):
    return DATA | {
        "body_revision": "rev1",
        "world_revision": "dock",
        "proposal": _detection(**kwargs),
    }


def _utc_window(**kwargs):
    return dict(CONTEXT | {"clock_id": "utc"}, start_ns=str(STAMP), end_ns=str(STAMP + 10)) | kwargs


def test_visual_label_reads_only_bound_inference_from_an_expired_historical_proposal(tmp_path):
    db = Images(tmp_path)
    db.seal(
        [_annotated(), _annotated(index=1, label="orange"), _annotated(index=2, confidence=0.5)],
        clock_id="utc",
    )
    selector = {"object_label": "orange cone", "min_confidence": 0.8}
    report = db.search(selector, recording_window=_utc_window())
    sample = _sample(report)
    assert sample["event_id"] == "cam-0"
    detected = sample["inference"]
    assert detected["regions"] == _detection()["regions"]
    assert detected["model"]["artifact_sha256"] == "d" * 64
    assert detected["request_digest"] == "1" * 64
    assert detected["response_sha256"] == "b" * 64
    assert detected["ood_status"] == "unknown"
    assert detected["rgb8_sha256"] == hashlib.sha256(RGB).hexdigest()
    assert not report["authorization_granted"]
    assert not db.search({"object_label": "Orange cone"}, recording_window=_utc_window())["hits"]
    assert not db.search(selector | {"model_sha256": "0" * 64}, recording_window=_utc_window())[
        "hits"
    ]


@pytest.mark.parametrize(
    "fault",
    [
        "frame_id",
        "world_revision",
        "body_revision",
        "calibration_revision",
        "bad-geometry",
        "clock",
        "capture",
        "rgb",
        "wrong-width",
        "ood",
        "no-plane",
        "bad-time",
        "response",
    ],
)
def test_stale_or_misbound_object_cannot_match_even_when_pixels_and_label_are_similar(
    tmp_path, fault
):
    db = Images(tmp_path)
    frame = _annotated()
    proposal = frame["proposal"]
    if fault in proposal["scope"]:
        proposal["scope"][fault] = "previous"
    elif fault == "bad-geometry":
        proposal["regions"][0]["box"][2] = 0
    elif fault == "capture":
        proposal["capture_timestamp_ns"] += 1
    elif fault == "bad-time":
        proposal["valid_until_ns"] = proposal["issued_at_ns"]
    elif fault == "rgb":
        frame["rgb8"] = base64.b64encode(RGB[::-1]).decode()
    elif fault == "wrong-width":
        proposal["provenance"]["image"]["width"] = 3
    elif fault == "ood":
        proposal["provenance"]["ood_status"] = "ood"
    elif fault == "no-plane":
        frame["rgb8"] = None
    elif fault == "response":
        proposal["provenance"]["response_sha256"] = "bad"
    clock = "cam" if fault == "clock" else "utc"
    db.seal([frame], clock_id=clock)
    report = db.search(
        {"object_label": "orange cone"}, recording_window=_utc_window(clock_id=clock)
    )
    assert report["status"] == "ABSTAIN" and report["hits"] == []
    assert report["expert_status"]["visual"] == "VISUAL_PROPOSAL_UNVERIFIED"


def test_unverified_negative_is_not_an_exhaustive_result_and_pixels_share_validation(
    tmp_path, monkeypatch
):
    from rosclaw.memory.runtime_retrieval import recorded_observations

    db = Images(tmp_path)
    tampered = _annotated(label="fence", index=1)
    tampered["rgb8"] = base64.b64encode(RGB[::-1]).decode()
    db.seal([_annotated(), tampered], clock_id="utc")
    selector = {"object_label": "orange cone"}
    report = db.search(selector, recording_window=_utc_window())
    assert report["status"] == "PARTIAL"
    assert report["omissions"]["visual"] == "VISUAL_PROPOSAL_UNVERIFIED"
    decoded = []
    decode = recorded_observations.decode_rgbd_planes

    def track(payload):
        decoded.append(payload["width"])
        return decode(payload)

    monkeypatch.setattr(recorded_observations, "decode_rgbd_planes", track)
    report = db.search(
        selector | {"event_id": "cam-0", "pixels_uv": [[1, 0]]}, recording_window=_utc_window()
    )
    sample = _sample(report)
    assert sample["rgb8_sha256"] == sample["inference"]["rgb8_sha256"]
    assert decoded == [2]


def _across(db, **kwargs):
    return db.search(
        {"object_label": "orange cone", "min_confidence": 0.7},
        recording_window=_utc_window(),
        recording_id=None,
        recent_recordings=True,
        **kwargs,
    )


def test_find_label_across_recordings_without_ids_order_by_score_not_catalog(tmp_path):
    db = Images(tmp_path)
    wanted = db.seal([_annotated(confidence=0.99)], "first", clock_id="utc")
    db.seal([_annotated()], "second", clock_id="utc")
    db.seal([_annotated(confidence=1)], "previous", clock_id="utc", calibration_revision="old")
    db.seal([_annotated(confidence=1)], "other", clock_id="utc", map_revision="other")
    db.seal([_annotated(label="cone")], "new", clock_id="utc")
    report = _across(db, top_k=1)
    assert report["status"] == "PARTIAL"
    assert report["omissions"] == {"visual": "TOP_K_BUDGET"}
    assert _sample(report)["inference"]["regions"][0]["confidence"] == 0.99
    assert report["hits"][0]["evidence"]["evidence_id"] == wanted
    report = _across(db)
    assert report["status"] == "FOUND"
    assert [hit["value"]["practice_id"] for hit in report["hits"]] == ["first", "second"]
    assert not report["authorization_granted"]
    for i in range(20):
        db.seal([_annotated(label="other")], "miss-" + str(i), clock_id="utc")
    report = _across(db)
    assert not report["hits"] and report["omissions"] == {"visual": "CANDIDATE_WINDOW_LIMIT"}


def test_unverified_window_unknown_does_not_erase_valid_hit_or_claim_coverage(tmp_path):
    db = Images(tmp_path)
    db.seal([_annotated()], "found", clock_id="utc")
    db.seal([DATA], "unknown", clock_id="utc")
    report = _across(db)
    assert report["status"] == "PARTIAL"
    assert report["omissions"] == {"visual": "VISUAL_PROPOSAL_UNVERIFIED"}
    assert _sample(report)["event_id"] == "cam-0"
    # Metadata corruption is different. A scope error aborts the expert.
    db.facts[next(iter(db.facts))]["scope_id"] = "Team"
    result = _across(db)
    assert result["hits"] == []
    assert result["expert_status"]["visual"] == "FACT_SCOPE_MISMATCH"


def test_sampling_event_ids_remains_specific_to_one_recording(tmp_path):
    db = Images(tmp_path)
    db.seal([DATA])
    for selector in ({"modality": "visual", "event_id": "cam-0"}, None):
        with pytest.raises(ValueError):
            _across(db, recording_search=selector)


def test_byte_budget_is_shared_even_on_unindexed_files(tmp_path, monkeypatch):
    from mcap.records import Chunk
    from mcap.stream_reader import StreamReader

    from rosclaw.sandbox import replay_analysis

    db = Images(tmp_path)
    db.seal([_annotated()], "one", clock_id="utc")
    last = db.seal([_annotated()], "two", clock_id="utc")
    asset = db.facts[last]["asset"]
    with (tmp_path / asset["path"]).open("rb") as stream:
        records = StreamReader(stream, emit_chunks=True).records
        decoded = sum(c.uncompressed_size for c in records if isinstance(c, Chunk))
    monkeypatch.setattr(replay_analysis, "MAX_RECORDING_BYTES", max(asset["size_bytes"], decoded))
    report = _across(db)
    assert report["status"] == "PARTIAL"
    assert report["hits"][0]["evidence"]["evidence_id"] == last
    assert report["omissions"] == {"visual": "RECORDING_SIZE_LIMIT"}


def test_compressed_unindexed_window_respects_decoded_byte_budget(tmp_path, monkeypatch):
    from rosclaw.sandbox import replay_analysis

    db = Images(tmp_path)
    frame = _annotated() | {"padding": "a" * 131072}
    key = db.seal([frame], clock_id="utc")
    size = db.facts[key]["asset"]["size_bytes"]
    assert size < 65536
    monkeypatch.setattr(replay_analysis, "MAX_RECORDING_BYTES", 65536)
    report = db.search({"object_label": "orange cone"}, recording_window=_utc_window())
    assert report["status"] == "ABSTAIN"
    assert report["omissions"] == {"visual": "RECORDING_SIZE_LIMIT"}


def _embedded(vector, *, index=0, **changes):
    embedding = {
        "model": _detection()["provenance"]["model"],
        "scope": _detection()["scope"],
        "source_timestamp_ns": 701 + index,
        "width": 2,
        "height": 2,
        "rgb8_sha256": hashlib.sha256(RGB).hexdigest(),
        "preprocessing_sha256": "e" * 64,
        "vector": vector,
    }
    return DATA | {
        "body_revision": "rev1",
        "world_revision": "dock",
        "visual_embedding": embedding | changes,
    }


def _compare(db, key, **changes):
    seed = {
        "recording_id": key,
        "event_id": "cam-0",
        "log_time_ns": str(STAMP),
        "max_cosine_distance": 0.2,
    }
    return db.search({"similar_to": seed | changes}, recording_id=None, recent_recordings=True)


def test_nearby_visual_frames_rank_by_same_embedding_space_without_exposing_vectors(tmp_path):
    db = Images(tmp_path)
    seed = db.seal([_embedded([2, 0, 0])], "source")
    db.seal([_embedded([0, 2, 0]), _embedded([1, 0.1, 0], index=1)], "nearest")
    db.seal([_embedded([0.5, 0.25, 0])], "other")
    db.seal([_embedded([-2, 0, 0])], "opposite")
    db.seal([_embedded([2, 0, 0])], "old", map_revision="floor2")
    result = _compare(db, seed)
    assert result["status"] == "FOUND"
    assert not result["authorization_granted"]
    assert [r["value"]["practice_id"] for r in result["hits"]] == ["nearest", "other"]
    assert '"vector"' not in json.dumps(result)
    (m,) = result["hits"][0]["value"]["window"]["matches"]
    assert m["event_id"] == "cam-1"
    info = m["similarity"]
    assert info["cosine_distance"] == pytest.approx(1 - 1 / 1.01**0.5)
    assert info["model"]["artifact_sha256"] == "d" * 64
    assert info["preprocessing_sha256"] == "e" * 64
    assert info["reference_recording_id"] == seed
    assert info["reference_fact_sha256"] == db.facts[seed]["content_hash"]
    assert info["reference_event_id"] == "cam-0"
    assert info["reference_rgb8_sha256"] == hashlib.sha256(RGB).hexdigest()
    assert info["reference_recording_sha256"] == db.facts[seed]["asset"]["sha256"]
    assert info["dimensions"] == 3
    assert _compare(db, seed, max_cosine_distance=0)["status"] == "ABSTAIN"
    assert _compare(db, seed, event_id="cam-wrong")["status"] == "ABSTAIN"
    assert _compare(db, seed, log_time_ns=str(STAMP + 1))["status"] == "ABSTAIN"
    db.facts[seed]["scope_id"] = "outsider"
    assert _compare(db, seed)["expert_status"]["visual"] == "FACT_SCOPE_MISMATCH"


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "wrong-rgb",
        "wrong-size",
        "wrong-stamp",
        "other-model",
        "other-preprocessing",
        "other-world",
        "wrong-body",
        "other-frame",
        "wrong-dimension",
        "zero",
        "nonfinite-norm",
        "oversized",
        "bool",
        "no-planes",
    ],
)
def test_incompatible_or_unverified_embedding_does_not_rank(tmp_path, fault):
    db = Images(tmp_path)
    seed = db.seal([_embedded([1, 0])], "seed")
    frame = _embedded([1, 0])
    vector = frame["visual_embedding"]
    if fault == "wrong-rgb":
        vector["rgb8_sha256"] = "2" * 64
    if fault == "wrong-size":
        vector.update(width=1, height=4)
    if fault == "wrong-stamp":
        vector["source_timestamp_ns"] = 700
    if fault == "missing":
        del frame["visual_embedding"]
    if fault == "no-planes":
        del frame["rgb8"]
    if fault == "other-model":
        vector["model"]["artifact_sha256"] = "f" * 64
    if fault == "other-preprocessing":
        vector["preprocessing_sha256"] = "f" * 64
    if fault == "other-world":
        vector["scope"]["world_revision"] = "different"
        frame["world_revision"] = "different"
    if fault == "wrong-body":
        vector["scope"]["body_revision"] = "different"
    if fault == "other-frame":
        vector["scope"]["frame_id"] = "different"
    if fault == "wrong-dimension":
        vector["vector"] = [1, 0, 0]
    if fault == "zero":
        vector["vector"] = [0, 0]
    if fault == "nonfinite-norm":
        vector["vector"] = [1.7e308, 1.7e308]
    if fault == "bool":
        vector["vector"] = [True, 0]
    if fault == "oversized":
        vector["vector"] = [1] * 4097
    db.seal([frame], "unverified")
    result = _compare(db, seed)
    assert not result["hits"] and result["status"] == "ABSTAIN"
    assert result["omissions"]["visual"].startswith("VISUAL_EMBEDDING_")
    db.seal([_embedded([1, 0])], "valid")
    report = _compare(db, seed)
    assert report["status"] == "PARTIAL" and len(report["hits"]) == 1


@pytest.mark.parametrize("bad_number", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_features_rejected_at_write_and_legacy_read(tmp_path, bad_number):
    from mcap.writer import Writer

    from rosclaw.contracts.perception import VisualEmbedding

    frame = _embedded([bad_number, 0])
    with pytest.raises(ValueError):
        VisualEmbedding.model_validate(frame["visual_embedding"])
    event = dict(
        **CONTEXT, event_id="cam-0", timestamp_ns=STAMP, source_timestamp_ns=701,
        robot_id="lab", practice_id="legacy", body_id="cam1", event_type="camera.rgbd_frame", payload=frame,
    )
    with McapWriter(tmp_path / "current.mcap") as out:
        assert out.write(event) is False

    db = Images(tmp_path)
    seed = db.seal([_embedded([1, 0])], "seed")
    key = db.seal([_embedded([1, 0])], "legacy")
    assert len(_compare(db, seed)["hits"]) == 1

    # A permissive exporter may have produced a structurally valid MCAP around
    # invalid JSON. Supply matching asset and fact hashes to exercise that reader.
    fact = db.facts[key]
    path = tmp_path / fact["asset"]["path"]
    with path.open("wb") as stream:
        writer = Writer(stream)
        writer.start()
        channel = writer.register_channel("/rosclaw/events", "json", 0)
        writer.add_message(channel, STAMP, json.dumps(event, allow_nan=True).encode(), STAMP)
        writer.finish()
    fact["asset"].update(size_bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    fact.pop("content_hash")
    fact["content_hash"] = _canonical_sha256(fact)
    result = _compare(db, seed)
    assert result["status"] == "ABSTAIN" and not result["hits"]
    assert result["omissions"] == {"visual": "RECORDING_INVALID"}


def test_approximate_reference_and_candidates_share_decoded_budget(tmp_path, monkeypatch):
    from rosclaw.sandbox import replay_analysis

    db = Images(tmp_path)
    seed = db.seal([_embedded([1, 0])], "seed")
    db.seal([_embedded([1, 0])], "candidate")
    monkeypatch.setattr(replay_analysis, "MAX_RECORDING_BYTES", 3300)
    report = _compare(db, seed)
    assert report["hits"] == [] and report["omissions"]["visual"] == "RECORDING_SIZE_LIMIT"


def test_reference_token_roundtrip_uses_decimal_time_and_never_returns_vector(tmp_path):
    db = Images(tmp_path)
    source = db.seal([_embedded([1, 0]), _embedded([1, 0], index=1)], "same")
    sample = _sample(db.search({"event_id": "cam-0"}))
    assert sample["log_time_ns_decimal"] == str(STAMP)
    ref = {
        "recording_id": source,
        "event_id": "cam-0",
        "log_time_ns": str(STAMP),
        "max_cosine_distance": 0,
    }
    found = db.search({"similar_to": ref})
    assert _sample(found)["event_id"] == "cam-1"
    assert _sample(found)["similarity"]["cosine_distance"] == 0
    for patch in (
        {"event_id": "cam-0"},
        {"object_label": "red"},
        {"modality": "motion-contact"},
        {"similar_to": ref | {"max_cosine_distance": 2.1}},
    ):
        with pytest.raises(ValueError):
            db.search({"similar_to": ref} | patch)


def test_same_pixel_depth_gate_excludes_bad_geometry_before_similarity_ranking(tmp_path):
    db = Images(tmp_path)
    seed = db.seal([_embedded([1, 0])], "source")

    def depth(z):
        return base64.b64encode(struct.pack("<4H", 0, z, 2000, 1250)).decode()

    db.seal([_embedded([1, 0]) | {"depth_16uc1_le": depth(900)}], "wrong-depth")
    db.seal([_embedded([1, 0.15]) | {"depth_16uc1_le": depth(457)}], "right-depth")
    assert _compare(db, seed)["hits"][0]["value"]["practice_id"] == "wrong-depth"
    gate = {"depth_uv": [1, 0], "max_depth_delta_m": 0.01}
    result = _compare(db, seed, **gate)
    assert result["status"] == "FOUND"
    assert result["hits"][0]["value"]["practice_id"] == "right-depth"
    m = _sample(result)
    depth_sample = m["similarity"]["depth"]
    assert depth_sample["uv"] == [1, 0]
    assert depth_sample["reference_z_m"] == pytest.approx(0.456)
    assert depth_sample["candidate_z_m"] == pytest.approx(0.457)
    assert depth_sample["abs_delta_m"] == pytest.approx(0.001)
    assert depth_sample["reference_plane_sha256"] == hashlib.sha256(DEPTH).hexdigest()
    for uv in ([0, 0], [500, 300]):
        missing = _compare(db, seed, depth_uv=uv, max_depth_delta_m=0.01)
        assert missing["status"] == "ABSTAIN"
        assert missing["expert_status"]["visual"] == "RGBD_DEPTH_UNVERIFIED"
    for patch in (
        {"depth_uv": [1, 0]},
        {"max_depth_delta_m": 0.01},
        gate | {"max_depth_delta_m": -1},
    ):
        with pytest.raises(ValueError):
            _compare(db, seed, **patch)


@pytest.mark.parametrize(
    "bad",
    [
        {"depth_unit_m": None},
        {"rectified": False},
        {"intrinsics": [3, 4, 0.5, 0.5]},
        {"depth_16uc1_le": base64.b64encode(bytes(8)).decode()},
    ],
)
def test_depth_failure_cannot_silently_fall_back_to_rgb(tmp_path, bad):
    db = Images(tmp_path)
    seed = db.seal([_embedded([1, 0])], "source")
    db.seal([_embedded([1, 0]) | bad], "other")
    report = _compare(db, seed, depth_uv=[1, 0], max_depth_delta_m=0.01)
    assert report["hits"] == [] and report["omissions"] == {"visual": "RGBD_DEPTH_UNVERIFIED"}


def test_resolve_practice_on_exact_authorized_body_before_paging(tmp_path):
    db = Images(tmp_path)
    target = db.seal([DATA], "known:run")
    for i in range(25):
        db.seal([DATA], "miss-" + str(i))

    def by_name(*, scope_id, body_id, practice_id, domains):
        assert domains == ("UNKNOWN",)
        assert (scope_id, body_id) == ("team", "cam1")
        return [row for row in db.facts.values() if row["practice_id"] == practice_id]

    db.find_practice_recordings = by_name

    def resolve(name, **changes):
        return db.search(
            {},
            recording_id=None,
            practice_id=name,
            recording_search=None,
            recording_window=None,
            **changes,
        )

    report = resolve("known:run", recording_streams={})
    (hit,) = report["hits"]
    assert hit["evidence"]["evidence_id"] == target
    assert hit["value"]["recording_streams"]["streams"][0]["last_event_id"] == "cam-0"
    assert resolve("KNOWN:RUN")["status"] == "ABSTAIN"
    for patch in ({"recent_recordings": True}, {"allowed_domains": ["SHADOW"]}):
        with pytest.raises(ValueError):
            resolve("known:run", **patch)
    for value in ("../known", "?", "", "a" * 129):
        with pytest.raises(ValueError):
            resolve(value)
    for patch in ({"recording_id": target}, {"recent_recordings": True}):
        with pytest.raises(ValueError):
            PhysicalMemoryQuery.model_validate(
                dict(body_id="cam1", allowed_domains=["UNKNOWN"], practice_id="known:run", **patch)
            )
    db.find_practice_recordings = lambda **_: [db.facts[target]] * 2
    assert resolve("known:run")["expert_status"]["recording"] == "RECORDING_AMBIGUOUS"
    db.find_practice_recordings = lambda **_: [db.facts[target]]
    assert resolve("KNOWN:RUN")["expert_status"]["recording"] == "FACT_SCOPE_MISMATCH"
    db.facts[target]["body_id"] = "other"
    assert resolve("known:run")["expert_status"]["recording"] == "FACT_SCOPE_MISMATCH"


def test_reference_by_practice_resolves_canonical_id_without_crossing_context(tmp_path):
    db = Images(tmp_path)
    key = db.seal([_embedded([1, 0])], "calibration-run")
    db.seal([_embedded([1, 0.01])], "similar")
    db.find_practice_recordings = lambda **params: [db.facts[key]]
    ref = {
        "practice_id": "calibration-run",
        "event_id": "cam-0",
        "log_time_ns": str(STAMP),
        "max_cosine_distance": 0.05,
    }
    report = db.search({"similar_to": ref}, recording_id=None, recent_recordings=True)
    assert _sample(report)["similarity"]["reference_recording_id"] == key
    with pytest.raises(ValueError):
        db.search({"similar_to": ref | {"recording_id": key}})
    ref.pop("practice_id")
    with pytest.raises(ValueError):
        db.search({"similar_to": ref})


def test_visual_reference_does_not_mix_unlabeled_and_fixture_frames(tmp_path):
    db = Images(tmp_path)
    quality = {"evidence_domain": "FIXTURE"}
    seed = db.seal([_embedded([1, 0])], "source", quality=quality)
    match = db.seal([_embedded([1, 0.1])], "nearest", quality=quality)
    other = db.seal([_embedded([1, 0])], "unlabeled")
    for key in (seed, match):
        fact = db.facts[key]
        fact["evidence_domain"] = "FIXTURE"
        fact.pop("content_hash")
        fact["content_hash"] = _canonical_sha256(fact)
    selector = {
        "similar_to": {
            "recording_id": seed,
            "event_id": "cam-0",
            "log_time_ns": str(STAMP),
            "max_cosine_distance": 0.2,
        }
    }
    result = db.search(
        selector, recording_id=None, recent_recordings=True, allowed_domains=["UNKNOWN", "FIXTURE"]
    )
    assert [h["evidence"]["evidence_id"] for h in result["hits"]] == [match]
    result = db.search(selector, recording_id=other, allowed_domains=["UNKNOWN", "FIXTURE"])
    assert not result["hits"]


@pytest.mark.parametrize(
    "quality", [{"evidence_domain": "FIXTURE"}, {"evidence_domain": "HARDWARE"}]
)
def test_asset_headers_cannot_change_frame_domain(tmp_path, quality):
    db = Images(tmp_path)
    db.seal([DATA], "unlabeled", quality=quality)
    report = db.search({})
    assert not report["hits"]
    assert report["expert_status"]["visual"] == "RECORDED_DOMAIN_MISMATCH"


def test_anchored_read_raw_pixels_without_implying_a_camera_transform(tmp_path):
    db = Images(tmp_path)
    db.seal(
        [DATA],
        clock_epoch=None,
        frame_id=None,
        calibration_revision=None,
        tf_revision=None,
        map_revision=None,
    )
    discovery = db.search({}, recording_window=None, recording_search=None, recording_streams={})
    (hit,) = discovery["hits"]
    page = hit["value"]["recording_streams"]
    assert page["streams"] == [] and page["incomplete_observations"] == 1
    assert page["raw_frames"] == [{"event_id": "cam-0", "log_time_ns": str(STAMP)}]
    event = page["raw_frames"][0]
    selector = {**event, "pixels_uv": [[1, 1]]}
    report = db.search(selector, recording_window=None)
    sample = _sample(report)
    assert sample["pixels"] == [
        {"uv": [1, 1], "rgb8": [12, 34, 56], "depth_raw": 1250, "camera_xyz_m": None}
    ]
    assert sample["log_time_ns_decimal"] == str(STAMP)
    assert sample["rgb8_sha256"] == hashlib.sha256(RGB).hexdigest()
    assert report["hits"][0]["value"]["window"]["raw_pixels_only"] is True
    assert not db.search(selector | {"log_time_ns": str(STAMP + 1)}, recording_window=None)["hits"]
    assert not db.search(selector | {"event_id": "other"}, recording_window=None)["hits"]
    assert not db.search(selector, recording_window=None, body_id="different")["hits"]
    assert not db.search(selector, recording_window=None, allowed_domains=["FIXTURE"])["hits"]
    assert not db.search(selector, recording_window=None, max_bytes=1024)["hits"]


def test_raw_sample_does_not_leak_unselected_events_or_expose_coordinates(tmp_path):
    db = Images(tmp_path)
    db.seal([DATA, DATA])
    selector = {"event_id": "cam-0", "log_time_ns": str(STAMP), "pixels_uv": [[1, 1]]}
    result = db.search(selector, recording_window=None)
    assert "cam-1" not in json.dumps(result)
    sample = _sample(result)
    assert sample["pixels"][0]["camera_xyz_m"] is None
    assert not db.search(selector | {"log_time_ns": str(STAMP + 1)}, recording_window=None)["hits"]
    assert not db.search(selector | {"pixels_uv": [[3, 0]]}, recording_window=None)["hits"]
    path = PracticeLayout(db.root).mcap_path("run")
    path.write_bytes(path.read_bytes()[:-1] + b"!")
    assert not db.search(selector, recording_window=None)["hits"]


@pytest.mark.parametrize(
    "wrong",
    [
        {"event_id": None},
        {"modality": "motion-contact"},
        {"object_label": "box"},
        {"pixels_uv": None},
        {"log_time_ns": -1},
        {"log_time_ns": True},
        {"log_time_ns": "1.0"},
        {"log_time_ns": "18446744073709551616"},
        {"pixels_uv": [[0, 0]] * 65},
    ],
)
def test_raw_samples_need_exact_identity_and_never_search_across_windows(tmp_path, wrong):
    db = Images(tmp_path)
    db.seal([DATA])
    selector = {"event_id": "cam-0", "log_time_ns": str(STAMP), "pixels_uv": [[1, 1]]}
    with pytest.raises(ValueError):
        db.search(selector | wrong, recording_window=None)
    with pytest.raises(ValueError):
        db.search(selector)
    with pytest.raises(ValueError):
        db.search(selector, recording_window=None, recording_streams={})
    with pytest.raises(ValueError):
        db.search(selector, recording_id=None, recent_recordings=True, recording_window=None)


def test_discovery_returns_a_bounded_page_of_unmapped_frames(tmp_path):
    db = Images(tmp_path)
    db.seal([DATA] * 61, frame_id=None)
    report = db.search({}, recording_window=None, recording_search=None, recording_streams={})
    page = report["hits"][0]["value"]["recording_streams"]
    assert len(page["raw_frames"]) == 32 and page["incomplete_observations"] == 61
    assert page["raw_frames"][0] == {"event_id": "cam-60", "log_time_ns": str(STAMP + 60)}
    assert page["raw_frames_truncated"]


def test_known_stream_does_not_lend_a_timestamp_to_a_later_frame():
    from rosclaw.memory.runtime_retrieval.recorded_observations import RecordingStreamsPage

    page = RecordingStreamsPage(None)
    frame = {**CONTEXT, "payload": DATA, "timestamp_ns": STAMP, "event_type": "camera.rgbd_frame"}
    page.add({**frame, "event_id": "first", "source_timestamp_ns": 7})
    page.add({**frame, "timestamp_ns": STAMP + 1, "event_id": "lost-source"})
    discovery = page.summary()
    assert discovery["streams"][0]["last_event_id"] == "first"
    assert discovery["incomplete_observations"] == 1
    assert discovery["raw_frames"] == [{"event_id": "lost-source", "log_time_ns": str(STAMP + 1)}]


@pytest.mark.parametrize("discovery", [True, False])
def test_visual_reference_cannot_change_identity_during_comparison(tmp_path, discovery):
    db = Images(tmp_path)
    key = db.seal([_embedded([1, 0]), _embedded([1, 0], index=1)], "sample")
    db.seal([_embedded([1, 0])], "other")
    read = db.read_practice_recording_fact

    def replace_after_reference(**kwargs):
        original = read(**kwargs)
        changed = dict(original, manifest_sha256="9" * 64)
        changed["content_hash"] = _canonical_sha256(
            {k: v for k, v in changed.items() if k != "content_hash"}
        )
        db.facts[key] = changed
        return original

    db.read_practice_recording_fact = replace_after_reference
    if discovery:
        result = _compare(db, key)
    else:
        result = db.search(
            {"similar_to": {"recording_id": key, "event_id": "cam-0", "log_time_ns": str(STAMP),
                            "max_cosine_distance": 0.2}},
            recording_id=key,
        )
    assert result["status"] == "ABSTAIN"
    assert not result["hits"]
    assert result["omissions"] == {"visual": "FACT_IDENTITY_CONFLICT"}


@pytest.mark.parametrize("by_practice", [False, True])
@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("gone", "FACT_NOT_FOUND"),
        ("scope", "FACT_SCOPE_MISMATCH"),
        ("digest", "FACT_IDENTITY_CONFLICT"),
        ("invalid", "FACT_INTEGRITY_ERROR"),
        ("denied", "SOURCE_UNAVAILABLE"),
        ("stable", None),
    ],
)
def test_visual_reference_must_still_resolve_after_reading_another_capture(
    tmp_path, by_practice, change, expected
):
    db = Images(tmp_path)
    seed = db.seal([_embedded([1, 0])], "reference")
    candidate = db.seal([_embedded([1, 0.01])], "candidate")
    seed_row = db.facts[seed]
    candidate_read = False

    def reference():
        if candidate_read and change == "denied":
            raise PermissionError
        return db.facts.get(seed)

    def resolve(**kw):
        row = reference()
        return [row] if row else []

    def read(*, scope_id, fact_id):
        nonlocal candidate_read
        if fact_id == seed:
            return reference()
        candidate_read = True
        if change == "gone":
            db.facts.pop(seed)
        if change == "scope":
            seed_row["scope_id"] = "other-team"
        if change in ("digest", "invalid"):
            seed_row["session_id"] = "different-run"
            if change == "digest":
                seed_row.pop("content_hash")
                seed_row["content_hash"] = _canonical_sha256(seed_row)
        return db.facts[fact_id]

    db.find_practice_recordings = resolve
    db.read_practice_recording_fact = read
    selector = {"practice_id": "reference"} if by_practice else {"recording_id": seed}
    reference_frame = dict(
        selector, event_id="cam-0", log_time_ns=str(STAMP), max_cosine_distance=0.2
    )
    result = db.search({"similar_to": reference_frame}, recording_id=candidate)
    assert candidate_read
    if expected is None:
        assert _sample(result)["similarity"]["reference_recording_id"] == seed
    else:
        assert result["hits"] == []
        assert result["omissions"] == {"visual": expected}


@pytest.mark.parametrize("duplicate", [False, True])
def test_visual_reference_by_name_must_remain_unique_and_bound(tmp_path, duplicate):
    db = Images(tmp_path)
    seed = db.seal([_embedded([1, 0])], "reference")
    candidate = db.seal([_embedded([1, 0.01])], "candidate")
    original = db.facts[seed]
    swapped = dict(original, episode_id="new-episode")
    swapped["id"] = _canonical_sha256(
        {k: swapped[k] for k in ("scope_id", "practice_id", "episode_id")}
    )
    swapped.pop("content_hash")
    swapped["content_hash"] = _canonical_sha256(swapped)
    rows = [original]
    db.find_practice_recordings = lambda **kw: list(rows)

    def replace_during_discovery(**kwargs):
        rows[:] = [original, swapped] if duplicate else [swapped]
        return [db.facts[candidate]]

    db.recent_recordings = replace_during_discovery
    ref = {
        "practice_id": "reference",
        "event_id": "cam-0",
        "log_time_ns": str(STAMP),
        "max_cosine_distance": 0.05,
    }
    result = db.search({"similar_to": ref}, recording_id=None, recent_recordings=True)
    assert not result["hits"]
    expected = "RECORDING_AMBIGUOUS" if duplicate else "FACT_IDENTITY_CONFLICT"
    assert result["omissions"] == {"visual": expected}


def test_recording_page_cannot_change_after_validation(tmp_path, monkeypatch):
    from rosclaw.storage import practice_recording_facts

    db = Images(tmp_path)
    later = db.seal([DATA], "later")
    db.seal([DATA], "first")
    original = practice_recording_facts.read_verified_recording

    def read(root, fact, **kwargs):
        if fact["practice_id"] == "first":
            db.facts[later]["scope_id"] = "private"
            db.facts[later]["asset"]["sha256"] = "0" * 64
        return original(root, fact, **kwargs)

    monkeypatch.setattr(practice_recording_facts, "read_verified_recording", read)
    result = db.search({}, recording_id=None, recent_recordings=True)
    assert "private" not in json.dumps(result)
    assert [hit["value"]["practice_id"] for hit in result["hits"]] == ["first", "later"]
    assert all(hit["evidence"]["scope_id"] == "team" for hit in result["hits"])


@pytest.mark.parametrize("tiny_seed", [True, False])
def test_nearly_underflowing_embedding_cannot_turn_an_oblique_vector_into_an_exact_match(tmp_path, tiny_seed):
    import math

    unit = math.ulp(0.0)
    diagonal = [unit, unit]
    horizontal = [1.0, 0.0]
    db = Images(tmp_path)
    seed = db.seal([_embedded(diagonal if tiny_seed else horizontal)], "seed")
    db.seal([_embedded(horizontal if tiny_seed else diagonal)], "candidate")
    strict = _compare(db, seed, max_cosine_distance=0.2)
    assert not strict["hits"] and strict["status"] == "ABSTAIN"
    permissive = _compare(db, seed, max_cosine_distance=0.3)
    [hit] = permissive["hits"]
    [match] = hit["value"]["window"]["matches"]
    assert match["similarity"]["cosine_distance"] == pytest.approx(1 - math.sqrt(0.5))


def test_zero_distance_gate_refuses_small_nonzero_angle(tmp_path):
    db = Images(tmp_path)
    seed = db.seal([_embedded([1.0, 0.0])], "seed")
    db.seal([_embedded([1.0, 1e-10])], "tilted")
    db.seal([_embedded([2.0, 0.0])], "parallel")
    exact = _compare(db, seed, max_cosine_distance=0)
    assert [hit["value"]["practice_id"] for hit in exact["hits"]] == ["parallel"]
    near = _compare(db, seed, max_cosine_distance=1e-19)
    assert [hit["value"]["practice_id"] for hit in near["hits"]] == ["parallel", "tilted"]
    [match] = near["hits"][1]["value"]["window"]["matches"]
    assert match["similarity"]["cosine_distance"] == pytest.approx(5e-21, rel=1e-12, abs=0)


def test_distance_rounding_cannot_make_distinct_directions_exact(tmp_path):
    db = Images(tmp_path)
    seed = db.seal([_embedded([1e250, 0.0])], "seed")
    db.seal([_embedded([1e250, 1e-250])], "tilted")
    db.seal([_embedded([1e-250, 0.0])], "parallel")
    db.seal([_embedded([-1e250, 0.0])], "opposite")
    db.seal([_embedded([0.0, 2.0])], "orthogonal")
    exact = _compare(db, seed, max_cosine_distance=0)
    assert [hit["value"]["practice_id"] for hit in exact["hits"]] == ["parallel"]
    result = _compare(db, seed, max_cosine_distance=2)
    scores = {
        hit["value"]["practice_id"]: hit["value"]["window"]["matches"][0]["similarity"]["cosine_distance"]
        for hit in result["hits"]
    }
    assert scores["parallel"] == 0 < scores["tilted"] < scores["orthogonal"] == 1 < scores["opposite"] == 2


def test_inclusive_orthogonal_distance_boundary(tmp_path):
    db = Images(tmp_path)
    seed = db.seal([_embedded([7, 23])], "seed")
    db.seal([_embedded([-23, 7])], "orthogonal")
    [hit] = _compare(db, seed, max_cosine_distance=1)["hits"]
    [match] = hit["value"]["window"]["matches"]
    assert match["similarity"]["cosine_distance"] == 1


@pytest.mark.parametrize("by_name", [False, True])
def test_recording_readback_does_not_follow_replaced_evidence(tmp_path, by_name):
    db = Images(tmp_path)
    key = db.seal([_annotated(confidence=0.99)], "first", clock_id="utc")
    db.find_practice_recordings = lambda **kw: [db.facts[key]]
    hit = _across(db)["hits"][0]
    selector = {"event_id": "cam-0", "pixels_uv": [[0, 0]]}
    args = {
        "recording_id": None if by_name else key,
        "practice_id": "first" if by_name else None,
        "recording_window": _utc_window(),
        "expected_recording_fact_sha256": hit["evidence"]["digest_sha256"],
    }
    assert _sample(db.search(selector, **args))["event_id"] == "cam-0"
    wrong = args | {"expected_recording_fact_sha256": db.facts[key]["asset"]["sha256"]}
    assert db.search(selector, **wrong)["omissions"] == {"visual": "FACT_DIGEST_MISMATCH"}
    assert db.seal([_annotated(confidence=0.75)], "first", clock_id="utc") == key
    stale = db.search(selector, **args)
    assert stale["status"] == "ABSTAIN" and not stale["hits"]
    assert stale["omissions"] == {"visual": "FACT_DIGEST_MISMATCH"}
    # A changed scope takes precedence over any digest comparison.
    db.facts[key]["scope_id"] = "other"
    assert db.search(selector, **args)["omissions"] == {"visual": "FACT_SCOPE_MISMATCH"}


def test_visual_reference_and_candidate_have_independent_fact_pins(tmp_path):
    db = Images(tmp_path)
    seed = db.seal([_embedded([1, 0])], "seed")
    candidate = db.seal([_embedded([1, 0.1])], "candidate")
    digests = [db.facts[key]["content_hash"] for key in (seed, candidate)]
    ref = {
        "recording_id": seed,
        "event_id": "cam-0",
        "log_time_ns": str(STAMP),
        "max_cosine_distance": 0.1,
        "expected_recording_fact_sha256": digests[0],
    }

    def match(reference, target):
        return db.search(
            {"similar_to": reference},
            recording_id=candidate,
            expected_recording_fact_sha256=target,
        )

    assert _sample(match(ref, digests[1]))["similarity"]["reference_fact_sha256"] == digests[0]
    assert _sample(match({k: v for k, v in ref.items() if not k.startswith("expected_")}, digests[1]))
    assert match(ref, digests[0])["omissions"] == {"visual": "FACT_DIGEST_MISMATCH"}
    assert _sample(_compare(db, seed, expected_recording_fact_sha256=digests[0]))
    db.seal([_embedded([1, 0.05])], "seed")
    for stale in (match(ref, digests[1]), _compare(db, seed, expected_recording_fact_sha256=digests[0])):
        assert not stale["hits"] and stale["omissions"] == {"visual": "FACT_DIGEST_MISMATCH"}


def test_ranked_recording_budget_preserves_best_evidence_first(tmp_path):
    db = Images(tmp_path)
    db.seal([_annotated(index=i, confidence=0.99) for i in range(4)], "best", clock_id="utc")
    db.seal([_annotated(confidence=0.75)], "runner-up", clock_id="utc")
    full = _across(db)
    assert full["status"] == "FOUND"
    best = full["hits"][0]
    assert best["value"]["practice_id"] == "best"
    for budget in (4100, 5100):
        report = _across(db, max_bytes=budget)
        assert len(json.dumps(report, ensure_ascii=False).encode()) <= budget
        assert report["status"] == "PARTIAL"
        assert report["omissions"] == {"visual": "CONTEXT_BUDGET_INSUFFICIENT"}
        (hit,) = report["hits"]
        assert hit["evidence"] == best["evidence"]
        window = hit["value"]["window"]
        assert window["match_count"] == 4 and window["matches_truncated"]
        count = len(window["matches"])
        assert 0 < count < 4
        assert window["matches"] == best["value"]["window"]["matches"][:count]
    assert _across(db, max_bytes=1024)["status"] == "ABSTAIN"


def test_oversized_recording_page_cannot_hide_conflicting_row(tmp_path):
    db = Images(tmp_path)
    key = db.seal([_annotated()], clock_id="utc")
    row = db.facts[key]
    changed = dict(row, manifest_sha256="9" * 64)
    changed["content_hash"] = _canonical_sha256(
        {k: v for k, v in changed.items() if k != "content_hash"}
    )
    from rosclaw.memory.seekdb_client import validate_physical_fact

    validate_physical_fact("practice_recording_facts", changed)
    db.recent_recordings = lambda **kw: [row] * kw["limit"] + [changed]
    report = _across(db)
    assert not report["hits"] and report["status"] == "ABSTAIN"
    assert report["omissions"] == {"visual": "CANDIDATE_WINDOW_LIMIT"}


def test_large_best_sample_cannot_promote_smaller_runner_up(tmp_path):
    db = Images(tmp_path)
    best = _annotated(confidence=0.99)
    best["proposal"]["regions"] *= 40
    db.seal([best], "best", clock_id="utc")
    db.seal([_annotated(confidence=0.75)], "runner-up", clock_id="utc")
    full = _across(db, max_bytes=16000)
    assert [h["value"]["practice_id"] for h in full["hits"]] == ["best", "runner-up"]
    report = _across(db, max_bytes=4100)
    assert report["status"] == "ABSTAIN" and not report["hits"]
    assert report["omissions"] == {"visual": "CONTEXT_BUDGET_INSUFFICIENT"}


def _color_only(frame):
    return {k: v for k, v in frame.items() if k not in DATA or k in ("rgb8", "width", "height")}


def test_color_recordings_retrieve_bound_regions_without_claiming_rgbd(tmp_path):
    db = Images(tmp_path)
    key = db.seal([_color_only(_annotated())], event_type="camera.rgb_frame", clock_id="utc")
    page = db.search({}, recording_window=None, recording_search=None, recording_streams={})
    (stream,) = page["hits"][0]["value"]["recording_streams"]["streams"]
    assert stream["event_type"] == "camera.rgb_frame"
    window = stream["recording_window"]
    found = _across(db)
    assert found["hits"][0]["evidence"]["evidence_id"] == key
    match = _sample(found)
    assert match["pixel_data"] == "RGB_ONLY"
    assert match["inference"]["regions"] == _detection()["regions"]
    assert "pixels" not in match and "depth" not in match
    assert _sample(db.search({}, recording_window=window))["pixel_data"] == "RGB_ONLY"
    blocked = db.search({"event_id": "cam-0", "pixels_uv": [[0, 0]]}, recording_window=window)
    assert not blocked["hits"] and blocked["omissions"] == {"visual": "RGBD_PLANES_MISSING"}


@pytest.mark.parametrize("rgb_is_seed", [True, False])
def test_similarity_accepts_color_features_and_never_substitutes_depth(tmp_path, rgb_is_seed):
    db = Images(tmp_path)
    rgb = db.seal([_color_only(_embedded([1, 0]))], "rgb", event_type="camera.rgb_frame")
    rgbd = db.seal([_embedded([1, 0.1])], "rgbd")
    seed = rgb if rgb_is_seed else rgbd
    match = _sample(_compare(db, seed))
    assert match["pixel_data"] == ("INLINE" if rgb_is_seed else "RGB_ONLY")
    assert 0 < match["similarity"]["cosine_distance"] < 0.01
    blocked = _compare(db, seed, depth_uv=[1, 0], max_depth_delta_m=0.1)
    assert not blocked["hits"] and blocked["omissions"] == {"visual": "RGBD_DEPTH_UNVERIFIED"}


@pytest.mark.parametrize("patch", [
    {"rgb8": None}, {"rgb8": base64.b64encode(RGB[::-1]).decode()},
    {"rgb_encoding": "bgr8"}, {"width": 1}, {"depth_16uc1_le": DATA["depth_16uc1_le"]},
    {"body_revision": "rev2"}, {"proposal": _detection(index=1)}, {"depth_ref": "other"},
])
def test_rgb_replay_rejects_unbound_or_mislabeled_color_proposals(tmp_path, patch):
    db = Images(tmp_path)
    db.seal([_color_only(_annotated()) | patch], event_type="camera.rgb_frame", clock_id="utc")
    report = _across(db)
    assert not report["hits"] and report["omissions"] == {"visual": "VISUAL_PROPOSAL_UNVERIFIED"}


def test_missing_depth_in_rgbd_recording_is_never_reinterpreted_as_color(tmp_path):
    db = Images(tmp_path)
    db.seal([_color_only(_annotated())], clock_id="utc")
    report = _across(db)
    assert not report["hits"] and report["omissions"] == {"visual": "VISUAL_PROPOSAL_UNVERIFIED"}
