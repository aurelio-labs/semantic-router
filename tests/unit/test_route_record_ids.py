"""Record identity should not depend on a backend service or vector values."""

import pytest

from semantic_router.index.pinecone import PineconeRecord
from semantic_router.index.postgres import PostgresIndexRecord


@pytest.mark.parametrize("backend", ["pinecone", "postgres"])
def test_exact_route_and_utterance_determine_record_id(backend):
    if backend == "postgres":
        pytest.importorskip("psycopg")

    def key(route, text, embedding):
        if backend == "pinecone":
            return PineconeRecord(route=route, utterance=text, values=embedding).id
        return PostgresIndexRecord(route=route, utterance=text, vector=embedding).id

    names = ("a b", "a-b", "a%20b", "a%2520b", " a b ")
    ids = {key(name, "same", [1.0, 0.0]) for name in names}
    assert len(ids) == len(names)
    assert ids == {key(name, "same", [0.0, 1.0]) for name in names}
    assert key("a b", "other", [1.0, 0.0]) not in ids
