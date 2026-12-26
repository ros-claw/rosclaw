"""Check the actual pinned tokenizer, CPU model and pooling with both input shapes."""

from pathlib import Path

import pytest

from rosclaw.embedding.minilm import MiniLMProvider


def test_minilm_cpu_padding_equivalence(monkeypatch):
    pytest.importorskip("pyseekdb")
    if not (Path.home() / ".cache/pyseekdb/onnx_models/all-MiniLM-L6-v2/onnx/model.onnx").is_file():
        pytest.skip("requires pinned offline MiniLM assets")
    import onnxruntime as ort

    provider = MiniLMProvider()
    model = provider._model
    calls = []
    original = ort.InferenceSession.run

    def observe(session, outputs, inputs):
        calls.append(inputs["attention_mask"].shape)
        return original(session, outputs, inputs)

    monkeypatch.setattr(ort.InferenceSession, "run", observe)
    mixed = ["", "左轮电流升高", "stop", "near café", "imu 1024"] * 7
    actual = provider.encode_documents(mixed)
    assert [batch for batch, _ in calls] == [32, 3]
    assert all(0 < width < 256 for _, width in calls)
    long = ["x " * 400, "short"]
    encoded = provider.encode_queries(long)
    assert calls[-1] == (2, 256)
    model.model = model.model.session
    assert actual == provider.encode_documents(mixed)
    assert encoded == provider.encode_queries(long)
    assert calls[-3:] == [(32, 256), (3, 256), (2, 256)]
