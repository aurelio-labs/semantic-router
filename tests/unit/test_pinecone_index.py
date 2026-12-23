"""Unit tests for PineconeIndex async delete (a local HTTP server) and scores."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from aiohttp import web

from semantic_router.index.pinecone import PineconeIndex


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
def test_query_scores_by_the_metric_of_the_index(stored, scores, passed, monkeypatch):
    monkeypatch.setenv("PINECONE_API_BASE_URL", "https://api.pinecone.io")
    monkeypatch.delenv("PINECONE_INDEX_NAME", raising=False)
    client = MagicMock()
    client.has_index.return_value = True
    client.describe_index.return_value = SimpleNamespace(**_described(stored))
    client.Index.return_value.query.return_value = MATCHES
    with patch.object(PineconeIndex, "_initialize_client", return_value=client):
        idx = PineconeIndex(api_key="k", index_name="i", metric=passed)

    got, routes = idx.query(vector=np.array([1.0, 0.0]))

    assert got.tolist() == scores
    assert routes == ["exact", "far"]
    assert idx.metric == stored


@pytest.mark.asyncio
@pytest.mark.parametrize("listed, dimensions", [(True, None), (True, 2), (False, 2)])
async def test_aquery_scores_by_the_metric_of_the_index(listed, dimensions):
    idx = PineconeIndex.model_construct(
        index_name="i",
        base_url="https://api.pinecone.io",
        region="us-east-1",
        metric="dotproduct",
        dimensions=dimensions,
        namespace="",
        host="",
    )
    indexes = {"indexes": [{"name": "i"}] if listed else []}
    with (
        patch.object(
            PineconeIndex, "_async_list_indexes", AsyncMock(return_value=indexes)
        ),
        patch.object(
            PineconeIndex,
            "_async_describe_index",
            AsyncMock(return_value=_described("euclidean")),
        ),
        patch.object(PineconeIndex, "_async_query", AsyncMock(return_value=MATCHES)),
    ):
        got, _, utterances = await idx.aquery(
            vector=np.array([1.0, 0.0]), return_utterances=True
        )

    assert got.tolist() == [1.0, 0.25]
    assert utterances == ["a", "b"]
