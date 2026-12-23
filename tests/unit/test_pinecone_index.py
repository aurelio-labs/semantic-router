"""Unit tests for PineconeIndex async requests — uses a local HTTP server."""

import json
from unittest.mock import AsyncMock, patch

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
