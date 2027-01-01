"""The record contract every index backend keeps, run against the real backends.

The index is the single source of truth for routes. IndexedRouter writes one record
per (route, utterance), with the route-level fields in reserved ``sr_`` metadata keys,
and ``get_routes`` rebuilds every route from those records alone.
"""

import hashlib

import numpy as np
import pytest

from semantic_router.index import (
    BaseIndex,
    HybridLocalIndex,
    LocalIndex,
    MongoDbIndex,
    PineconeIndex,
    PostgresIndex,
    QdrantIndex,
)
from semantic_router.index.postgres import IndexType
from semantic_router.route import Route
from semantic_router.routers.indexed import _record_metadata
from semantic_router.schema import Metric, SparseEmbedding

DIMS = 3

ROUTES = [
    Route(
        name="politics",
        utterances=["isn't politics the best thing ever", "what are your opinions"],
        description="Talk about politics.",
        confidence_threshold=0.8,
        metadata={"team": "a"},
    ),
    # its name starts with another route's name, so a delete must match names exactly
    Route(name="politics_extra", utterances=["who will win the election"]),
    Route(name="chitchat", utterances=["how's the weather today?"]),
]
N_RECORDS = sum(len(r.utterances) for r in ROUTES)


def _seed(text: str) -> int:
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16)


def records(index: BaseIndex, routes: list[Route]) -> dict:
    """The add() arguments IndexedRouter builds for these routes."""
    pairs = [(r, u) for r in routes for u in r.utterances]
    vectors = [np.random.default_rng(_seed(u)).standard_normal(DIMS) for _, u in pairs]
    kwargs: dict = {
        "embeddings": [(v / np.linalg.norm(v)).tolist() for v in vectors],
        "routes": [r.name for r, _ in pairs],
        "utterances": [u for _, u in pairs],
        "metadata_list": [_record_metadata(r) for r, _ in pairs],
    }
    if isinstance(index, HybridLocalIndex):
        kwargs["sparse_embeddings"] = [
            SparseEmbedding.from_dict({_seed(u) % 50: 1.0}) for _, u in pairs
        ]
    return kwargs


def as_dicts(routes: list[Route]) -> dict:
    return {
        r.name: {
            "utterances": sorted(r.utterances),
            "description": r.description,
            "confidence_threshold": r.confidence_threshold,
            "metadata": r.metadata,
        }
        for r in routes
    }


@pytest.fixture(
    params=[
        LocalIndex,
        HybridLocalIndex,
        PineconeIndex,
        PostgresIndex,
        QdrantIndex,
        MongoDbIndex,
    ],
    ids=lambda cls: cls.__name__,
)
def index(request, make_index) -> BaseIndex:
    return make_index(request.param)


def test_get_routes_rebuilds_the_routes(index):
    index.add(**records(index, ROUTES))

    assert as_dicts(index.get_routes()) == as_dicts(ROUTES)
    politics = next(r for r in index.get_routes() if r.name == "politics")
    assert politics.description == "Talk about politics."
    assert politics.confidence_threshold == 0.8
    # reserved keys are stripped, so a route's metadata reads back as it was written
    assert politics.metadata == {"team": "a"}


@pytest.mark.asyncio
async def test_aget_routes_matches_get_routes(index):
    await index.aadd(**records(index, ROUTES))

    assert as_dicts(await index.aget_routes()) == as_dicts(ROUTES)
    assert as_dicts(index.get_routes()) == as_dicts(ROUTES)


def test_unset_route_fields_read_back_as_none(index):
    index.add(**records(index, ROUTES))

    extra = next(r for r in index.get_routes() if r.name == "politics_extra")
    assert extra.description is None
    assert extra.confidence_threshold is None
    assert extra.metadata == {}


def test_adding_the_same_routes_again_upserts(index):
    index.add(**records(index, ROUTES))
    index.add(**records(index, ROUTES))

    assert len(index.get_utterances()) == N_RECORDS
    assert as_dicts(index.get_routes()) == as_dicts(ROUTES)


@pytest.mark.asyncio
async def test_aadd_the_same_routes_again_upserts(index):
    await index.aadd(**records(index, ROUTES))
    await index.aadd(**records(index, ROUTES))

    assert len(await index.aget_utterances()) == N_RECORDS


def test_adding_again_updates_the_route_fields(index):
    index.add(**records(index, ROUTES))
    changed = ROUTES[0].model_copy(
        update={
            "description": "Politics, rewritten.",
            "confidence_threshold": 0.5,
            "metadata": {"team": "c"},
        }
    )
    index.add(**records(index, [changed]))

    politics = next(r for r in index.get_routes() if r.name == "politics")
    assert politics.description == "Politics, rewritten."
    assert politics.confidence_threshold == 0.5
    assert politics.metadata == {"team": "c"}
    assert len(index.get_utterances()) == N_RECORDS


def _changed_settings() -> tuple[Route, dict]:
    # drops the description and a metadata key, so nothing old may be left behind
    changed = ROUTES[0].model_copy(
        update={
            "description": None,
            "confidence_threshold": 0.5,
            "metadata": {"owner": "c"},
        }
    )
    return changed, _record_metadata(changed)


def _query_for(kwargs: dict, utterance: str) -> dict:
    i = kwargs["utterances"].index(utterance)
    query: dict = {"vector": np.array(kwargs["embeddings"][i]), "top_k": 1}
    if "sparse_embeddings" in kwargs:
        query["sparse_vector"] = kwargs["sparse_embeddings"][i]
    return query


def test_update_metadata_changes_only_that_routes_settings(index):
    kwargs = records(index, ROUTES)
    index.add(**kwargs)
    query = _query_for(kwargs, "what are your opinions")
    before, _ = index.query(**query)
    changed, metadata = _changed_settings()

    index.update_metadata("politics", metadata)
    index.update_metadata("not stored", metadata)

    assert as_dicts(index.get_routes()) == as_dicts([changed, *ROUTES[1:]])
    assert [u.metadata for u in index.get_utterances() if u.route == "politics"] == [
        metadata
    ] * 2
    # the vectors are as they were
    after, names = index.query(**query)
    assert names == ["politics"]
    assert after == pytest.approx(before)


@pytest.mark.asyncio
async def test_aupdate_metadata_changes_only_that_routes_settings(index):
    kwargs = records(index, ROUTES)
    await index.aadd(**kwargs)
    query = _query_for(kwargs, "what are your opinions")
    before, _ = await index.aquery(**query)
    changed, metadata = _changed_settings()

    await index.aupdate_metadata("politics", metadata)
    await index.aupdate_metadata("not stored", metadata)

    assert as_dicts(await index.aget_routes()) == as_dicts([changed, *ROUTES[1:]])
    after, names = await index.aquery(**query)
    assert names == ["politics"]
    assert after == pytest.approx(before)


def test_delete_removes_only_that_route(index):
    index.add(**records(index, ROUTES))
    index.delete("politics")

    assert {r.name for r in index.get_routes()} == {"politics_extra", "chitchat"}
    assert len(index.get_utterances()) == N_RECORDS - 2


@pytest.mark.asyncio
async def test_adelete_removes_only_that_route(index):
    await index.aadd(**records(index, ROUTES))
    await index.adelete("politics")

    assert {r.name for r in await index.aget_routes()} == {"politics_extra", "chitchat"}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["delete", "adelete"])
async def test_pinecone_delete_matches_last_separator(make_index, use_async):
    index = make_index(PineconeIndex)
    routes = [
        Route(name="a", utterances=["one", "two"]),
        Route(name="a#b", utterances=["three"]),
        Route(name="a#b#c", utterances=["four"]),
    ]
    index.add(**records(index, routes))

    for name, count, remaining in [
        ("a", 2, routes[1:]),
        ("a", 0, routes[1:]),
        ("a#b", 1, routes[2:]),
    ]:
        deleted = await index.adelete(name) if use_async else index.delete(name)
        assert len(deleted) == count
        assert as_dicts(index.get_routes()) == as_dicts(remaining)


@pytest.mark.asyncio
async def test_an_index_that_was_never_written_has_no_routes(index):
    assert index.get_routes() == []
    assert await index.aget_routes() == []


@pytest.mark.asyncio
async def test_aquery_finds_the_nearest_route(index):
    kwargs = records(index, ROUTES)
    index.add(**kwargs)
    i = kwargs["utterances"].index("how's the weather today?")
    query: dict = {"vector": np.array(kwargs["embeddings"][i]), "top_k": 1}
    if "sparse_embeddings" in kwargs:
        query["sparse_vector"] = kwargs["sparse_embeddings"][i]

    _, names = await index.aquery(**query)

    assert names == ["chitchat"]


@pytest.mark.asyncio
@pytest.mark.parametrize("top_k", [0, -1])
@pytest.mark.parametrize("route_filter", [None, ["politics"]], ids=["all", "filtered"])
async def test_top_k_below_one_is_rejected_before_any_index_work(
    index, top_k, route_filter
):
    query: dict = {
        "vector": np.ones(DIMS),
        "top_k": top_k,
        "route_filter": route_filter,
    }
    if isinstance(index, HybridLocalIndex):
        query["sparse_vector"] = {0: 1.0}

    with pytest.raises(ValueError, match="top_k must be at least 1; use top_k=None"):
        index.query(**query)
    with pytest.raises(ValueError, match="top_k must be at least 1; use top_k=None"):
        await index.aquery(**query)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "index_cls",
    [PineconeIndex, PostgresIndex, QdrantIndex, MongoDbIndex],
    ids=lambda c: c.__name__,
)
@pytest.mark.parametrize("route_filter", [None, ["politics"]], ids=["all", "filtered"])
async def test_remote_indexes_reject_top_k_none_before_any_index_work(
    index_cls, make_index, route_filter
):
    index = make_index(index_cls)
    query = {
        "vector": np.ones(DIMS),
        "top_k": None,
        "route_filter": route_filter,
    }

    with pytest.raises(
        ValueError,
        match="top_k=None is only supported by LocalIndex and HybridLocalIndex",
    ):
        index.query(**query)
    with pytest.raises(
        ValueError,
        match="top_k=None is only supported by LocalIndex and HybridLocalIndex",
    ):
        await index.aquery(**query)


@pytest.mark.asyncio
async def test_query_returns_the_matched_utterances_when_asked(index):
    kwargs = records(index, ROUTES)
    index.add(**kwargs)
    i = kwargs["utterances"].index("how's the weather today?")
    query: dict = {"vector": np.array(kwargs["embeddings"][i]), "top_k": 2}
    if "sparse_embeddings" in kwargs:
        query["sparse_vector"] = kwargs["sparse_embeddings"][i]

    scores, names, utterances = index.query(**query, return_utterances=True)
    ascores, anames, autterances = await index.aquery(**query, return_utterances=True)

    # some backends return hits best first, LocalIndex worst first
    best, abest = int(np.argmax(scores)), int(np.argmax(ascores))
    assert names[best] == anames[abest] == "chitchat"
    assert utterances[best] == autterances[abest] == "how's the weather today?"
    # each utterance is the record behind its route and score
    by_text = dict(zip(kwargs["utterances"], kwargs["routes"]))
    assert [by_text[u] for u in utterances] == list(names)
    assert [by_text[u] for u in autterances] == list(anames)
    assert len(scores) == len(ascores) == 2
    assert len(index.query(**query)) == 2  # the default shape is unchanged


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "index_cls", [HybridLocalIndex, PineconeIndex], ids=lambda c: c.__name__
)
async def test_query_and_aquery_take_a_sparse_vector_as_a_dict(index_cls, make_index):
    index = make_index(index_cls)
    kwargs = records(index, ROUTES)
    kwargs["sparse_embeddings"] = [
        SparseEmbedding.from_dict({_seed(u) % 50: 1.0}) for u in kwargs["utterances"]
    ]
    index.add(**kwargs)
    i = kwargs["utterances"].index("how's the weather today?")
    query: dict = {
        "vector": np.array(kwargs["embeddings"][i]),
        "top_k": 1,
        "sparse_vector": kwargs["sparse_embeddings"][i].to_dict(),
    }

    _, names = index.query(**query)
    _, anames = await index.aquery(**query)

    assert names == anames == ["chitchat"]


# the query is the "near" record itself; "far" is sqrt(20) away, or 6 by manhattan
@pytest.mark.parametrize(
    "metric, near, far",
    [
        (Metric.COSINE, 1.0, 0.6),
        (Metric.DOTPRODUCT, 25.0, 15.0),
        (Metric.EUCLIDEAN, 1.0, 1 / (1 + 20**0.5)),
        (Metric.MANHATTAN, 1.0, 1 / (1 + 6)),
    ],
    ids=["cosine", "dotproduct", "euclidean", "manhattan"],
)
@pytest.mark.parametrize("index_cls", [PostgresIndex, QdrantIndex])
@pytest.mark.asyncio
async def test_the_closest_record_scores_highest_on_every_metric(
    index_cls, metric, near, far, make_index
):
    index = make_index(index_cls)
    index.metric = metric
    if index_cls is PostgresIndex:
        index.index_type = IndexType.HNSW  # pgvector's ivfflat has no manhattan
    index.add(
        embeddings=[[3.0, 4.0, 0.0], [5.0, 0.0, 0.0]],
        routes=["near", "far"],
        utterances=["a", "b"],
    )
    vector = np.array([3.0, 4.0, 0.0])

    for scores, names in (
        index.query(vector=vector, top_k=2),
        await index.aquery(vector=vector, top_k=2),
    ):
        assert dict(zip(names, scores)) == pytest.approx({"near": near, "far": far})


def test_delete_index_then_add_recreates_it(index):
    # IndexedRouter rebuilds the index this way when a fitted sparse encoder refits
    index.add(**records(index, ROUTES))
    index.delete_index()
    index.add(**records(index, ROUTES[:1]))

    assert {r.name for r in index.get_routes()} == {"politics"}


@pytest.mark.parametrize(
    "index_cls",
    [LocalIndex, PostgresIndex, QdrantIndex, MongoDbIndex],
    ids=lambda c: c.__name__,
)
def test_dense_only_index_rejects_sparse_embeddings(index_cls, make_index):
    index = make_index(index_cls)
    kwargs = records(index, ROUTES)
    kwargs["sparse_embeddings"] = [SparseEmbedding.from_dict({0: 1.0})] * N_RECORDS

    with pytest.raises(ValueError, match="dense vectors only"):
        index.add(**kwargs)


def test_postgres_adds_the_metadata_column_to_an_older_table(make_index):
    import psycopg

    index = make_index(PostgresIndex)
    assert isinstance(index, PostgresIndex)
    # a table as 0.x created it, with no metadata column
    with psycopg.connect(index.connection_string) as conn:
        # CREATE EXTENSION IF NOT EXISTS is not atomic under parallel pytest workers;
        # the loser hits the unique index on pg_extension. Treat it as "already exists".
        try:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        except psycopg.errors.UniqueViolation:
            conn.rollback()
        conn.execute(
            f"CREATE TABLE {index._get_table_name()} (id VARCHAR(255) PRIMARY KEY, "
            f"route VARCHAR(255), utterance TEXT, vector VECTOR({DIMS}))"
        )
        conn.execute(f"COMMENT ON COLUMN {index._get_table_name()}.vector IS '{DIMS}'")

    index.add(**records(index, ROUTES))

    assert as_dicts(index.get_routes()) == as_dicts(ROUTES)


@pytest.mark.parametrize("backend", [PineconeIndex, PostgresIndex])
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.asyncio
async def test_distinct_routes_with_the_same_normalized_name(
    make_index, backend, use_async
):
    index = make_index(backend)
    routes = [Route(name=name, utterances=["same"]) for name in ("a b", "a-b", " a b ")]
    kwargs = records(index, routes)
    if use_async:
        await index.aadd(**kwargs)
    else:
        index.add(**kwargs)
    assert as_dicts(index.get_routes()) == as_dicts(routes)

    await index.aadd(**records(index, routes[::-1]), batch_size=1)
    assert len(index) == 3
    if use_async:
        await index.adelete("a b")
    else:
        index.delete("a b")
    assert as_dicts(index.get_routes()) == as_dicts(routes[1:])


@pytest.mark.parametrize("backend", [PineconeIndex, PostgresIndex])
@pytest.mark.parametrize("old_name", ["a b", "a-b"])
@pytest.mark.asyncio
async def test_upsert_preserves_legacy_route_identity(make_index, backend, old_name):
    import uuid

    index = make_index(backend)
    index.dimensions = DIMS
    other_name = "a-b" if old_name == "a b" else "a b"
    # Seed a pre-upgrade record independently of the current ID generator.
    if isinstance(index, PineconeIndex):
        index.index = index._init_index(force_create=True)
        index.index.upsert(
            vectors=[
                {
                    "id": "a-b#" + hashlib.sha256(b"same").hexdigest(),
                    "values": [1.0, 0.0, 0.0],
                    "metadata": {"sr_route": old_name, "sr_utterance": "same"},
                }
            ],
            namespace=index.namespace,
        )
        index = make_index(PineconeIndex, name=index.index_name)
    else:
        index._init_index(force_create=True)
        ns = uuid.uuid5(uuid.NAMESPACE_DNS, "a-b")
        conn = index._connect()
        conn.execute(
            f"INSERT INTO {index._get_table_name()} (id, route, utterance, vector) "
            "VALUES (%s, %s, 'same', '[1,0,0]')",
            ("a-b#" + str(uuid.uuid5(ns, "same")), old_name),
        )
        conn.commit()

    old = Route(name=old_name, utterances=["same"], description="updated")
    other = Route(name=other_name, utterances=["same"])
    index.add(**records(index, [other, old]))
    assert as_dicts(index.get_routes()) == as_dicts([old, other])
    await index.aadd(**records(index, [old, other]))
    assert len(index) == 2
    updated = other.model_copy(update={"description": "other route"})
    await index.aupdate_metadata(other_name, _record_metadata(updated))
    assert as_dicts(index.get_routes()) == as_dicts([old, updated])
    await index.adelete(other_name)
    assert as_dicts(index.get_routes()) == as_dicts([old])
    index.delete(old_name)
    assert len(index) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_new_pinecone_index_skips_legacy_fetch(make_index, use_async):
    from unittest.mock import patch

    from semantic_router.index.pinecone import _legacy_ids

    index = make_index(PineconeIndex)
    kwargs = records(index, ROUTES)
    with patch(
        "semantic_router.index.pinecone._legacy_ids", wraps=_legacy_ids
    ) as lookup:
        if use_async:
            await index.aadd(**kwargs)
        else:
            index.add(**kwargs)
        lookup.assert_not_called()
    assert as_dicts(index.get_routes()) == as_dicts(ROUTES)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_qdrant_delete_before_first_add_is_a_noop(make_index, use_async):
    index = make_index(QdrantIndex)
    if use_async:
        assert await index.adelete("missing") == []
    else:
        assert index.delete("missing") is None
    assert not index.is_ready()
