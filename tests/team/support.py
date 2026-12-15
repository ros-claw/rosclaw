"""SQLite fixture for the independent Team contract tests."""

import sqlite3
from pathlib import Path


def team_connection(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    schema = Path(__file__).parents[1] / "fixtures" / "legacy_team.sql"
    connection.executescript(schema.read_text())
    return connection
