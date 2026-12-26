"""Offline SeekDB ONNX provider using the same pinned assets as CI."""

from __future__ import annotations

import hashlib
from functools import cached_property
from pathlib import Path
from typing import Any

from .errors import EmbeddingUnavailableError, ModelRevisionChangedError
from .profile import MINILM_384


class MiniLMProvider:
    profile = MINILM_384

    @cached_property
    def _model(self) -> Any:
        root = Path.home() / ".cache/pyseekdb/onnx_models/all-MiniLM-L6-v2"
        manifest = Path(__file__).with_suffix(".sha256").read_text(encoding="ascii")
        for line in manifest.splitlines():
            expected, name = line.split()
            try:
                with (root / "onnx" / name).open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        raise ModelRevisionChangedError(f"MiniLM asset digest mismatch: {name}")
            except OSError as exc:
                raise EmbeddingUnavailableError(f"Local MiniLM asset unavailable: {name}") from exc

        from pyseekdb.utils.embedding_functions import OnnxEmbeddingFunction

        class OfflineModel(OnnxEmbeddingFunction):
            def _download_model_if_not_exists(self) -> None:
                # The SDK checks again on every call, even after model initialization.
                # Missing files must never trigger downloads during a read or write.
                return None

        return OfflineModel(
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
