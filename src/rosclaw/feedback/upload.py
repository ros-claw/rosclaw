"""Manual submission of explicitly shared feedback categories."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import requests

from rosclaw import __version__

from .config import FeedbackConfig
from .consent import ConsentManager
from .export import FeedbackExporter


class FeedbackUploader:
    def __init__(self, home: Path) -> None:
        self.home = Path(home)
        self.manager = ConsentManager(home)

    def upload(
        self,
        *,
        redact: bool,
        days: int = 30,
        dry_run: bool = False,
        include_media: bool = False,
    ) -> dict[str, Any]:
        if redact is not True:
            return {"ok": False, "error": "redaction_required"}
        if include_media is not False:
            return {"ok": False, "error": "media_upload_unsupported"}
        if type(dry_run) is not bool or type(days) is not int or not 1 <= days <= 366:
            return {"ok": False, "error": "invalid_options"}
        config = FeedbackConfig.load(self.home)
        endpoint = config.recipient()
        timeout = config.upload["timeout_seconds"]
        retries = config.upload["max_retries"]
        limit = config.upload["max_bundle_mb"]
        if (
            not endpoint
            or type(timeout) not in (int, float)
            or not 0 < timeout <= 60
            or type(retries) is not int
            or not 0 <= retries <= 3
            or type(limit) not in (float, int)
            or not 0 < limit <= 25
        ):
            return {"ok": False, "error": "invalid_upload_settings"}

        identity = self.manager.installation.get_anonymous_installation_id()
        consent = self.manager.show(config=config)
        if not dry_run and not (identity and consent.rich_feedback):
            return {"ok": False, "error": "rich_feedback_consent_required"}
        exporter = FeedbackExporter(self.home)
        try:
            data, count = exporter.submission(days, config)
            if len(data) > limit * 1024 * 1024:
                return {"ok": False, "error": "bundle_too_large"}
            if dry_run:
                return {
                    "ok": True,
                    "dry_run": True,
                    "bundle_path": str(exporter.save(data)),
                    "feedback_event_count": count,
                    "media_files": [],
                }
        except (OSError, ValueError, OverflowError, RecursionError):
            return {"ok": False, "error": "bundle_failed"}
        if not count:
            return {"ok": False, "error": "no_shareable_events"}
        # Only immutable bytes are retried. No local export path is opened for upload.
        metadata = {
            "schema_version": "rosclaw.feedback.upload.v1",
            "anonymous_installation_id": identity,
            "client_version": __version__,
            "redacted": True,
            "media_count": 0,
            "days": days,
        }
        headers = {
            "User-Agent": f"rosclaw/{__version__}",
            "Idempotency-Key": hashlib.sha256(data).hexdigest(),
        }
        for attempt in range(retries + 1):
            current = FeedbackConfig.load(self.home)
            if (
                current != config
                or self.manager.show(config=current) != consent
                or self.manager.installation.get_anonymous_installation_id() != identity
            ):
                return {"ok": False, "error": "upload_settings_changed"}
            try:
                response = requests.post(
                    endpoint,
                    data=metadata,
                    files={"bundle": ("feedback.tar.gz", data, "application/gzip")},
                    headers=headers,
                    timeout=timeout,
                    allow_redirects=False,
                )
            except requests.Timeout:
                if attempt < retries:
                    continue
                return {"ok": False, "error": "timeout"}
            except requests.RequestException:
                return {"ok": False, "error": "request_error"}
            if not 200 <= response.status_code < 300:
                return {"ok": False, "error": "http_error", "status": response.status_code}
            try:
                body = response.json()
            except (ValueError, RecursionError):
                return {"ok": False, "error": "invalid_response"}
            if not isinstance(body, dict) or body.get("ok") is not True:
                return {"ok": False, "error": "upload_not_accepted"}
            receipt = body.get("request_id")
            if isinstance(receipt, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", receipt):
                return {"ok": True, "request_id": receipt}
            return {"ok": True}
        return {"ok": False, "error": "upload_failed"}
