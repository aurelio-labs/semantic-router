"""Unit tests for PostgresIndex record ids (no database needed)."""

import pytest

from semantic_router.index.postgres import PostgresIndexRecord, clean_route_name


def test_clean_route_name_distinguishes_space_hyphen_and_percent():
    # "a b" used to clean to "a-b", colliding with the "a-b" route.
    assert clean_route_name("a b") == "a%20b"
    assert clean_route_name("a-b") == "a-b"
    assert clean_route_name("a%20b") == "a%2520b"


def test_record_ids_distinguish_space_and_hyphen_route_names():
    pytest.importorskip("psycopg")
    space = PostgresIndexRecord(route="a b", utterance="same", vector=[1.0, 0.0])
    hyphen = PostgresIndexRecord(route="a-b", utterance="same", vector=[0.0, 1.0])
    assert space.id != hyphen.id
    assert hyphen.id.startswith("a-b#")
    # Re-adding the exact same route and utterance stays idempotent.
    again = PostgresIndexRecord(route="a b", utterance="same", vector=[0.0, 1.0])
    assert again.id == space.id
