"""Unit tests for PineconeIndex: async requests (a local HTTP server) and scores."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import numpy as np
import pytest
from aiohttp import web

from semantic_router.index.pinecone import (
    PineconeIndex,
    PineconeRecord,
    clean_route_name,
)


async def _serve(status: int, body: str):
    async def handler(request):
        return web.Response(status=status, text=body)

    app = web.Application()
    app.router.add_post("/vectors/delete", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]
    return runner, f"http://127.0.0.1:{port}"


def _index(host: str) -> PineconeIndex:
    idx = PineconeIndex.model_construct(
        host=host,
        base_url="https://api.pinecone.io",
        headers={},
        namespace="",
    )
    return idx


def _patched():
    return (
        patch.object(PineconeIndex, "ais_ready", AsyncMock(return_value=True)),
        patch.object(
            PineconeIndex,
            "_async_get_route_ids",
            AsyncMock(return_value=["r#1", "r#2"]),
        ),
    )


@pytest.mark.asyncio
async def test_adelete_raises_when_the_delete_request_fails():
    runner, host = await _serve(503, "service unavailable")
    try:
        idx = _index(host)
        p1, p2 = _patched()
        with p1, p2:
            with pytest.raises(Exception, match="Failed to delete vectors: 503"):
                await idx.adelete("r")
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_adelete_returns_ids_on_success():
    runner, host = await _serve(200, "{}")
    try:
        idx = _index(host)
        p1, p2 = _patched()
        with p1, p2:
            assert await idx.adelete("r") == ["r#1", "r#2"]
    finally:
        await runner.cleanup()


async def _init_async(*replies):
    """Run _init_async_index against a server that gives one reply per request."""
    pending = list(replies)

    async def handler(request):
        status, body = pending.pop(0)
        return web.Response(
            status=status, text=body if isinstance(body, str) else json.dumps(body)
        )

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    idx = PineconeIndex.model_construct(
        index_name="test",
        dimensions=3,
        metric="dotproduct",
        cloud="aws",
        region="us-east-1",
        host="",
        base_url=f"http://127.0.0.1:{runner.addresses[0][1]}",
        headers={},
        namespace="",
    )
    try:
        await idx._init_async_index()
    finally:
        await runner.cleanup()
    assert not pending
    return idx


NO_INDEXES: tuple[int, dict] = (200, {"indexes": []})
NOT_FOUND = (404, {"status": 404, "error": {"code": "NOT_FOUND"}})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body"),
    [
        (401, {"status": 401, "error": {"message": "Invalid API Key"}}),
        (503, "Service Unavailable"),
    ],
)
async def test_init_async_index_raises_when_the_list_request_fails(status, body):
    with pytest.raises(Exception, match=f"Failed to list indexes: {status}"):
        await _init_async((status, body))


@pytest.mark.asyncio
async def test_init_async_index_raises_when_the_create_request_fails():
    forbidden = (403, {"status": 403, "error": {"message": "Quota exceeded"}})
    with pytest.raises(Exception, match="Failed to create index: 403 .*Quota exceeded"):
        await _init_async(NO_INDEXES, NOT_FOUND, forbidden)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [201, 409])
async def test_init_async_index_uses_the_index_after_creating_it(status):
    described = (200, {"host": "test-1a2b.svc.pinecone.io", "dimension": 3})
    idx = await _init_async(NO_INDEXES, NOT_FOUND, (status, {}), described)
    assert idx.host.endswith("test-1a2b.svc.pinecone.io")


@pytest.mark.asyncio
async def test_init_async_index_takes_the_metric_of_an_index_created_meanwhile():
    described = (200, {"host": "h.pinecone.io", "dimension": 3, "metric": "euclidean"})
    idx = await _init_async(NO_INDEXES, NOT_FOUND, (409, {}), described)
    assert idx.metric == "euclidean"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer, asks_again",
    [
        ((403, '{"status": 403, "error": {}}'), False),
        ((403, "Forbidden"), False),
        # a passing failure is tried again on the next query
        ((503, '{"status": 503, "error": {}}'), True),
        ((503, "Service Unavailable"), True),
        ((429, "Too Many Requests"), True),
        ((200, "<html>"), True),
        ((200, "{}"), True),
        ((200, '{"metric": null}'), True),
        ((200, '{"metric": ""}'), True),
        ((200, "null"), True),
        (aiohttp.ClientConnectionError(), True),
        (asyncio.TimeoutError(), True),
    ],
    ids=str,
)
async def test_aquery_goes_through_when_the_metric_cannot_be_read(answer, asks_again):
    idx = PineconeIndex.model_construct(
        index_name="i",
        base_url="https://api.pinecone.io",
        region="us-east-1",
        metric="dotproduct",
        dimensions=2,
        host="https://h.pinecone.io",
    )
    get = AsyncMock(side_effect=[answer, (200, json.dumps(_described("euclidean")))])
    with (
        patch.object(PineconeIndex, "_async_get_index", get),
        patch.object(PineconeIndex, "_async_query", AsyncMock(return_value=MATCHES)),
    ):
        got = [(await idx.aquery(vector=np.array([1.0, 0.0])))[0] for _ in range(3)]

    assert got[0].tolist() == [0.0, 9.0]
    assert got[1].tolist() == got[2].tolist()
    assert got[1].tolist() == ([1.0, 0.25] if asks_again else [0.0, 9.0])
    assert get.await_count == (2 if asks_again else 1)
    assert get.await_args.kwargs["timeout"] <= 10


# Pinecone scores a euclidean index by squared distance, lowest best
MATCHES = {
    "matches": [
        {"score": 0.0, "metadata": {"sr_route": "exact", "sr_utterance": "a"}},
        {"score": 9.0, "metadata": {"sr_route": "far", "sr_utterance": "b"}},
    ]
}


def _described(metric: str) -> dict:
    return {
        "name": "i",
        "metric": metric,
        "dimension": 2,
        "host": "h.pinecone.io",
        "status": {"ready": True},
    }


@pytest.mark.parametrize("passed", ["dotproduct", "euclidean"])
@pytest.mark.parametrize(
    "stored, scores", [("euclidean", [1.0, 0.25]), ("cosine", [0.0, 9.0])]
)
@pytest.mark.parametrize("host", ["", "https://h.pinecone.io"], ids=["", "host"])
def test_query_scores_by_the_metric_of_the_index(
    stored, scores, passed, host, monkeypatch
):
    monkeypatch.setenv("PINECONE_API_BASE_URL", "https://api.pinecone.io")
    monkeypatch.delenv("PINECONE_INDEX_NAME", raising=False)
    client = MagicMock()
    client.has_index.return_value = True
    client.describe_index.return_value = SimpleNamespace(**_described(stored))
    client.Index.return_value.query.return_value = MATCHES
    with patch.object(PineconeIndex, "_initialize_client", return_value=client):
        idx = PineconeIndex(api_key="k", index_name="i", metric=passed, host=host)

    got, routes = idx.query(vector=np.array([1.0, 0.0]))

    assert got.tolist() == scores
    assert routes == ["exact", "far"]
    assert idx.metric == stored
    assert idx.host == "https://h.pinecone.io"


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["", "https://h.pinecone.io"], ids=["", "host"])
@pytest.mark.parametrize("listed, dimensions", [(True, None), (True, 2), (False, 2)])
async def test_aquery_scores_by_the_metric_of_the_index(listed, dimensions, host):
    idx = PineconeIndex.model_construct(
        index_name="i",
        base_url="https://api.pinecone.io",
        region="us-east-1",
        metric="dotproduct",
        dimensions=dimensions,
        namespace="",
        host=host,
    )
    indexes = {"indexes": [{"name": "i"}] if listed else []}
    with (
        patch.object(
            PineconeIndex, "_async_list_indexes", AsyncMock(return_value=indexes)
        ),
        patch.object(
            PineconeIndex,
            "_async_get_index",
            AsyncMock(return_value=(200, json.dumps(_described("euclidean")))),
        ),
        patch.object(PineconeIndex, "_async_query", AsyncMock(return_value=MATCHES)),
    ):
        got, _, utterances = await idx.aquery(
            vector=np.array([1.0, 0.0]), return_utterances=True
        )

    assert got.tolist() == [1.0, 0.25]
    assert utterances == ["a", "b"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "namespace, namespaces, count",
    [
        ("", None, 0),
        ("", {}, 0),
        ("a", {"b": {"vector_count": 2}}, 0),
        ("a", {"a": {"vector_count": 1}, "b": {"vector_count": 2}}, 1),
        (None, {}, 0),
        (None, {"": {"vector_count": 3}, "b": {"vector_count": 2}}, 3),
    ],
)
async def test_counts_the_vectors_of_the_namespace(namespace, namespaces, count):
    stats = {"dimension": 3}
    if namespaces is not None:
        stats["namespaces"] = namespaces
    idx = PineconeIndex.model_construct(namespace=namespace)
    idx.index = MagicMock()
    idx.index.describe_index_stats.return_value = stats

    assert len(idx) == count
    assert idx.describe().vectors == count
    with (
        patch.object(PineconeIndex, "ais_ready", AsyncMock(return_value=True)),
        patch.object(
            PineconeIndex, "_async_describe_index_stats", AsyncMock(return_value=stats)
        ),
    ):
        assert await idx.alen() == count


def test_record_ids_distinguish_space_hyphen_and_percent_route_names():
    # "a b" used to clean to "a-b", so with the same utterance it overwrote
    # the "a-b" record on upsert (and vice versa).
    ids = {
        route: PineconeRecord(values=[1.0, 0.0], route=route, utterance="same").id
        for route in ("a b", "a-b", "a%20b")
    }
    assert len(set(ids.values())) == 3
    assert ids["a-b"].startswith("a-b#")
    # Re-adding the exact same route and utterance stays idempotent.
    again = PineconeRecord(values=[0.0, 1.0], route="a b", utterance="same")
    assert again.id == ids["a b"]
    assert clean_route_name("a b") == "a%20b"
