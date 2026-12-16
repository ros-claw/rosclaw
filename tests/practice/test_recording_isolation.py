"""The event recorder must work independently of the legacy control-cycle buffer."""

import subprocess
import sys

from rosclaw.practice.recorder import PracticeRecorder
from rosclaw.runtime.bus import RuntimeBus


def test_runtime_recording_uses_only_its_data_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "recordings"
    recorder = PracticeRecorder(RuntimeBus(), data_root=root)
    recorder.initialize()
    try:
        assert set(tmp_path.iterdir()) == {root}
        assert recorder._flywheel is None
        recorder.start_recording()
        first = recorder._flywheel
        assert first is not None and first._storage_path == root / "flywheel"
        recorder.stop_recording()
        recorder.start_recording()
        assert recorder._flywheel is first
        assert set(tmp_path.iterdir()) == {root}
    finally:
        recorder.stop()


def test_event_only_recorder_does_not_import_flywheel(tmp_path):
    probe = """
import sys
from rosclaw.practice.recorder import PracticeRecorder
from rosclaw.runtime.bus import RuntimeBus
recorder = PracticeRecorder(RuntimeBus(), data_root=sys.argv[1])
recorder.initialize()
recorder.start()
recorder.stop()
assert 'rosclaw.data.flywheel' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", probe, str(tmp_path / "data")], cwd=tmp_path, check=True)


def test_legacy_constructor_respects_workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recorder = PracticeRecorder("bot", data_root=tmp_path / "scope")
    recorder.initialize()
    try:
        assert recorder._flywheel._storage_path == tmp_path / "scope" / "flywheel"
        assert not (tmp_path / "rosclaw_data").exists()
    finally:
        recorder.stop()
