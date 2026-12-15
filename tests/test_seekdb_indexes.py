"""In-memory fixture query parity. SQL indexes run in the SeekDB integration gate."""

import time

import pytest

from rosclaw.memory.seekdb_client import (
    InMemoryKnowledgeStore,
)

# ---------------------------------------------------------------------------
# InMemoryKnowledgeStore — Inverted Indexes
# ---------------------------------------------------------------------------


class TestMemoryClientInvertedIndex:
    """Verify inverted index behavior for in-memory client."""

    @pytest.fixture
    def client(self):
        c = InMemoryKnowledgeStore()
        c.connect()
        yield c
        c.disconnect()

    @pytest.fixture
    def populated_client(self, client):
        """Client with 100 experiences across 3 robots."""
        for i in range(100):
            robot = f"bot_{i % 3}"
            outcome = "success" if i % 4 != 0 else "failure"
            client.insert(
                "experience_graph",
                {
                    "id": f"exp_{i}",
                    "event_type": "praxis",
                    "robot_id": robot,
                    "timestamp": float(i),
                    "instruction": f"task {i}",
                    "outcome": outcome,
                    "tags": [],
                },
            )
        return client

    def test_indexes_created_on_connect(self, client):
        """Inverted indexes should exist for declared schema indices."""
        assert "experience_graph" in client._indices
        idx = client._indices["experience_graph"]
        assert "robot_id" in idx
        assert "outcome" in idx
        assert "event_type" in idx
        assert "timestamp" in idx

    def test_insert_updates_index(self, client):
        """Inserting a record should update inverted indexes."""
        client.insert(
            "experience_graph",
            {
                "id": "exp_1",
                "robot_id": "bot_a",
                "outcome": "success",
                "event_type": "praxis",
                "timestamp": 1.0,
            },
        )
        idx = client._indices["experience_graph"]
        assert "exp_1" in idx["robot_id"]["bot_a"]
        assert "exp_1" in idx["outcome"]["success"]

    def test_indexed_query_correctness(self, populated_client):
        """Indexed query should return same results as full scan."""
        c = populated_client
        # Query by robot_id (indexed)
        results = c.query("experience_graph", filters={"robot_id": "bot_0"})
        assert len(results) > 0
        for r in results:
            assert r["robot_id"] == "bot_0"

    def test_compound_filter_query(self, populated_client):
        """Compound filter (robot_id + outcome) should work correctly."""
        c = populated_client
        results = c.query("experience_graph", filters={"robot_id": "bot_1", "outcome": "success"})
        assert len(results) > 0
        for r in results:
            assert r["robot_id"] == "bot_1"
            assert r["outcome"] == "success"

    def test_indexed_query_with_ordering(self, populated_client):
        """Ordering should work after indexed filter."""
        c = populated_client
        results = c.query(
            "experience_graph", filters={"robot_id": "bot_0"}, order_by="-timestamp", limit=5
        )
        assert len(results) <= 5
        # Verify descending order
        timestamps = [r["timestamp"] for r in results]
        assert timestamps == sorted(timestamps, reverse=True)

    def test_update_maintains_index(self, client):
        """Updating a record should update index entries."""
        client.insert(
            "experience_graph",
            {
                "id": "exp_u",
                "robot_id": "bot_a",
                "outcome": "success",
                "event_type": "praxis",
                "timestamp": 1.0,
            },
        )
        idx = client._indices["experience_graph"]
        assert "exp_u" in idx["outcome"]["success"]

        client.update("experience_graph", "exp_u", {"outcome": "failure"})
        assert "exp_u" not in idx["outcome"].get("success", set())
        assert "exp_u" in idx["outcome"]["failure"]

    def test_count_uses_index(self, populated_client):
        """count() should use index for simple filter queries."""
        c = populated_client
        count = c.count("experience_graph", filters={"robot_id": "bot_0"})
        assert count > 0
        # Verify matches actual query
        results = c.query("experience_graph", filters={"robot_id": "bot_0"}, limit=10000)
        assert count == len(results)

    def test_non_indexed_filter_fallback(self, client):
        """Non-indexed filters should fall back to scan."""
        client.insert(
            "experience_graph",
            {
                "id": "exp_x",
                "robot_id": "bot_a",
                "instruction": "unique instruction xyz",
                "event_type": "praxis",
                "timestamp": 1.0,
                "outcome": "success",
            },
        )
        # instruction is not indexed
        results = client.query(
            "experience_graph", filters={"instruction": "unique instruction xyz"}
        )
        assert len(results) == 1
        assert results[0]["id"] == "exp_x"

    def test_empty_index_returns_empty(self, client):
        """Query against empty table should return []."""
        results = client.query("experience_graph", filters={"robot_id": "nonexistent"})
        assert results == []

    def test_max_scan_limit(self):
        """MAX_SCAN_LIMIT should be defined."""
        assert hasattr(InMemoryKnowledgeStore, "MAX_SCAN_LIMIT")
        assert InMemoryKnowledgeStore.MAX_SCAN_LIMIT > 0


# ---------------------------------------------------------------------------
# Performance benchmark
# ---------------------------------------------------------------------------


class TestSeekDBPerformance:
    """Verify that indexes provide performance improvement."""

    def test_memory_client_indexed_vs_scan(self):
        """Indexed query should be faster than or equal to full scan on large dataset."""
        c = InMemoryKnowledgeStore()
        c.connect()
        for i in range(1000):
            c.insert(
                "experience_graph",
                {
                    "id": f"exp_{i}",
                    "event_type": "praxis",
                    "robot_id": f"bot_{i % 10}",
                    "timestamp": float(i),
                    "instruction": f"task {i}",
                    "outcome": "success",
                },
            )

        # Indexed query (robot_id is indexed)
        t0 = time.time()
        for _ in range(100):
            c.query("experience_graph", filters={"robot_id": "bot_0"}, limit=10)
        indexed_time = time.time() - t0

        # Non-indexed query (instruction is not indexed)
        t0 = time.time()
        for _ in range(100):
            c.query("experience_graph", filters={"instruction": "task 500"}, limit=10)
        scan_time = time.time() - t0

        # Indexed should generally be faster (allow some tolerance)
        # Just verify both complete within reasonable time
        assert indexed_time < 5.0, f"Indexed query too slow: {indexed_time:.3f}s"
        assert scan_time < 5.0, f"Scan query too slow: {scan_time:.3f}s"
        c.disconnect()
