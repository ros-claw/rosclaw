"""Bind the data-bearing SIM journey to its dedicated, pre-provisioned database."""

import math
import os
from urllib.parse import urlparse

from rosclaw.memory.seekdb_client import SeekDBSQLStore


def simulation_dsn() -> str:
    dsn = os.getenv("ROSCLAW_SIM_SEEKDB_URL", "")
    try:
        parsed = urlparse(dsn)
        # This fixture runs inside one isolated network namespace. Even a
        # different login or URL spelling must not target the default database.
        default = urlparse(os.getenv("ROSCLAW_SEEKDB_URL", ""))
        if (
            not parsed.path.strip("/")
            or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed.query
            or parsed.fragment
            or (
                (parsed.port or 2881) == (default.port or 2881)
                and parsed.path.strip("/").lower() == default.path.strip("/").lower()
            )
            or parsed.path.strip("/").lower() == "rosclaw"
        ):
            raise ValueError
        SeekDBSQLStore(dsn)  # Validate without opening or mutating the database.
    except ValueError:
        raise ValueError(
            "ROSCLAW_SIM_SEEKDB_URL must point to a dedicated, provisioned SeekDB database"
        ) from None
    return dsn


def verified_experience(verification, duration):
    """Reopen the dedicated SIM database and match one measured, verified mission."""
    from rosclaw.memory.interface import MemoryInterface

    mission = verification["mission_id"]
    memory = MemoryInterface(
        verification["body_id"], seekdb_client=SeekDBSQLStore(simulation_dsn())
    )
    memory.initialize()
    try:
        row = memory.get_experience(mission)
        if (
            not row
            or row["outcome"] != "success"
            or not math.isclose(row["duration_sec"], duration, abs_tol=1e-6)
            or row["metadata"]["raw"]["verification"] != verification
        ):
            raise RuntimeError("live Memory semantic/timing/verification persistence failed")
        queries = {}
        for query in (
            "complete room cleaning",
            "cleaning coverage",
            "区域清扫",
            "完成整个房间清扫。",
            "clean the entire room",
        ):
            results = memory.find_similar_experiences(query, outcome_filter="success")
            if not results or results[0]["id"] != mission:
                raise RuntimeError("live accepted cleaning mission not retrievable")
            queries[query] = mission
        return row, queries
    finally:
        memory.stop()
