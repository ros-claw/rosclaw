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

    def seal(self, frames, practice_id="run"):
        path = PracticeLayout(self.root).mcap_path(practice_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with McapWriter(path) as writer:
            for idx, payload in enumerate(frames):
                writer.write(
                    dict(
                        **CONTEXT,
                        event_id=f"cam-{idx}",
                        timestamp_ns=STAMP + idx,
                        source_timestamp_ns=701 + idx,
                        robot_id="lab",
                        practice_id=practice_id,
                        body_id="cam1",
                        event_type="camera.rgbd_frame",
                        payload=payload,
                    )
                )
        identity = {"practice_id": practice_id, "scope_id": "team", "episode_id": practice_id}
        key = _canonical_sha256(identity)
        fact = dict(
            **identity,
            id=key,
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
