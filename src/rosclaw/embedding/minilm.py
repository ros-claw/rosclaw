"""Offline SeekDB ONNX provider using the same pinned assets as CI."""

from __future__ import annotations

import hashlib
from functools import cached_property
from pathlib import Path
from typing import Any

from .profile import MINILM_384


class MiniLMProvider:
    profile = MINILM_384

    @cached_property
    def _model(self) -> Any:
        root = Path.home() / ".cache/pyseekdb/onnx_models/all-MiniLM-L6-v2"
        manifest = Path(__file__).with_suffix(".sha256").read_text(encoding="ascii")
        for line in manifest.splitlines():
            expected, name = line.split()
            with (root / "onnx" / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"MiniLM asset digest mismatch: {name}")

        from pyseekdb.utils.embedding_functions import OnnxEmbeddingFunction

        return OnnxEmbeddingFunction(
            model_name=root.name, hf_model_id=self.profile.model_id,
            dimension=self.profile.dimension, download_path=root,
        )

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, row)) for row in self._model(texts)] if texts else []

    encode_queries = encode_documents

    def health(self) -> dict:
        try:
            vector = self.encode_queries(["check"])[0]
            return {"ok": len(vector) == self.profile.dimension, "dimension": len(vector)}
        except Exception as exc:
            return {"ok": False, "error": type(exc).__name__}
