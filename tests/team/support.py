"""SQLite fixture for the independent Team contract tests."""

import sqlite3
from pathlib import Path

from rosclaw.storage.migrations import MigrationRunner


def team_connection(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    MigrationRunner().apply(connection, "sqlite")
    return connection
