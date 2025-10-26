"""Fixtures for registry tests."""
import pytest
from agvision.core.db.client import DBClient

@pytest.fixture(autouse=True)
def cleanup_tables():
    """Clean up test tables between tests."""
    with DBClient().transaction() as cur:
        cur.execute("""
        DROP TABLE IF EXISTS runs CASCADE;
        DROP TABLE IF EXISTS models CASCADE;
        DROP TABLE IF EXISTS benchmarks CASCADE;
        """)