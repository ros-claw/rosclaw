"""Exercise the pinned interactive SDK and the actual mission writer lease."""

import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

from rosclaw.agentd.pi_entry import find_pi_agent_entry
from tests.agentd.test_n1_single_workspace import _prepare_home
from tests.agentd.test_product_journey import PtySession

pytestmark = pytest.mark.skipif(not find_pi_agent_entry(), reason="Native Agent dist is not built")


@pytest.mark.parametrize("release_rejected", [False, True])
def test_interactive_quit_reports_the_active_mission_lease_outcome(tmp_path, release_rejected):
    # No prompt or provider request. The local configuration is sufficient to
    # launch Native and bind the default simulation mission.
    home, env = _prepare_home(tmp_path, "http://127.0.0.1:1/v1")
    env["PI_OFFLINE"] = "1"
    workdir = tmp_path / "workspace"
    workdir.mkdir()
    session = PtySession(
        [sys.executable, "-m", "rosclaw.entrypoint", "chat", "--workspace", str(workdir)],
        env,
        log_path=tmp_path / "interactive-shutdown.log",
        cwd=workdir,
    )
    try:
        session.expect(b"ROSClaw Native Agent", timeout=15)
        transcripts = home / "agent" / "sessions"
        [writer] = transcripts.glob("*.jsonl.owner.json")
        database = home / "agentd" / "missions.db"
        with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as conn:
            [(lease_id,)] = conn.execute("SELECT lease_id FROM pi_session_leases").fetchall()
        if release_rejected:
            # Exercise the installed agent's real response to a token mismatch.
            with closing(sqlite3.connect(database)) as conn, conn:
                conn.execute(
                    "UPDATE pi_session_leases SET lease_token_hash = ? WHERE lease_id = ?",
                    ("0" * 64, lease_id),
                )
        for _ in range(20):
            if session.proc.poll() is not None:
                break
            session.send("/quit\r")
            try:
                session.proc.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                continue
        returncode = session.proc.wait(timeout=6)
        assert (returncode != 0) is release_rejected
        assert not writer.exists()
        with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as conn:
            row = conn.execute(
                "SELECT 1 FROM pi_session_leases WHERE lease_id = ?", (lease_id,)
            ).fetchone()
        assert (row is not None) is release_rejected
    finally:
        session.stop()
