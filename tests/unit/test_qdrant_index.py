"""Unit tests for QdrantIndex — uses in-memory Qdrant, no server needed."""

import uuid
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

pytest.importorskip("qdrant_client", reason="qdrant-client not installed")

from qdrant_client import models

from semantic_router.index.qdrant import (
    SR_ROUTE_PAYLOAD_KEY,
    QdrantIndex,
)
from semantic_router.schema import Metric

DIMS = 4


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_index(namespace=None, index_name=None):
    """Create a QdrantIndex backed by an in-memory Qdrant store."""
    return QdrantIndex(
        index_name=index_name or f"test-{uuid.uuid4().hex[:8]}",
        dimensions=DIMS,
        namespace=namespace,
    )


def rand_vecs(n, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, DIMS)).astype(np.float32)
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).tolist()


@pytest.fixture
def shared_pair():
    """Two QdrantIndex instances backed by the same in-memory QdrantClient.

    Path-based Qdrant uses an exclusive file lock so two clients can't open
    the same directory simultaneously. Sharing the client object is the clean
    way to give two QdrantIndex instances a truly shared collection without
    needing a live server.
    """
    from qdrant_client import QdrantClient

    client = QdrantClient(location=":memory:")
    collection = f"shared-{uuid.uuid4().hex[:8]}"

    def _make(namespace):
        idx = make_index(namespace=namespace, index_name=collection)
        idx.client = client  # replace isolated client with shared one
        return idx

    return _make


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_url_alone_needs_no_location(self):
        # location defaults to in-memory; a url must replace it, not clash with it
        idx = QdrantIndex(index_name="x", url="http://localhost:6333")
        assert idx.location is None
        assert idx.url == "http://localhost:6333"

    def test_an_unknown_keyword_is_an_error(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="collection_name"):
            QdrantIndex(collection_name="x")

    def test_defaults(self):
        idx = make_index()
        assert idx.namespace is None
        assert not idx._collection_initialized

    def test_namespace_stored(self):
        idx = make_index(namespace="org-abc")
        assert idx.namespace == "org-abc"
        assert not idx._collection_initialized

    def test_clients_initialized(self):
        idx = make_index()
        assert idx.client is not None
        # aclient is None for in-memory (qdrant-client limitation)
        assert idx.aclient is None


# ---------------------------------------------------------------------------
# _build_filter
# ---------------------------------------------------------------------------


class TestBuildFilter:
    def test_no_namespace_no_base(self):
        idx = make_index()
        assert idx._build_filter() is None

    def test_no_namespace_with_base(self):
        idx = make_index()
        base = models.Filter(
            must=[models.FieldCondition(key="x", match=models.MatchValue(value="y"))]
        )
        assert idx._build_filter(base) is base  # returned unchanged

    def test_namespace_no_base(self):
        idx = make_index(namespace="org-1")
        f = idx._build_filter()
        assert f is not None
        assert len(f.must) == 1
        cond = f.must[0]
        assert cond.key == "namespace"
        assert cond.match.value == "org-1"

    def test_namespace_with_base(self):
        idx = make_index(namespace="org-1")
        base = models.Filter(
            must=[
                models.FieldCondition(
                    key=SR_ROUTE_PAYLOAD_KEY, match=models.MatchAny(any=["billing"])
                )
            ]
        )
        f = idx._build_filter(base)
        assert len(f.must) == 2
        # One element must be the namespace FieldCondition
        ns_items = [
            c
            for c in f.must
            if isinstance(c, models.FieldCondition) and c.key == "namespace"
        ]
        assert len(ns_items) == 1
        assert ns_items[0].match.value == "org-1"
        # The base Filter must be present unchanged
        assert base in f.must


# ---------------------------------------------------------------------------
# _init_collection
# ---------------------------------------------------------------------------


class TestInitCollection:
    def test_creates_collection(self):
        idx = make_index()
        idx._init_collection()
        assert idx._collection_initialized
        assert idx.client.collection_exists(idx.index_name)

    def test_idempotent(self):
        idx = make_index()
        idx._init_collection()
        idx._init_collection()  # must not raise
        assert idx._collection_initialized

    def test_deferred_until_first_write(self):
        idx = make_index()
        assert not idx._collection_initialized
        idx.add(rand_vecs(1), ["r"], ["u"])
        assert idx._collection_initialized

    def test_creates_payload_index_for_namespace(self):
        idx = make_index(namespace="org-x")
        idx._init_collection()
        # Collection should exist; payload index creation is a no-op in local mode
        assert idx.client.collection_exists(idx.index_name)


# ---------------------------------------------------------------------------
# add / payload / UUIDs
# ---------------------------------------------------------------------------


class TestAdd:
    def test_add_writes_points(self):
        idx = make_index()
        idx.add(
            embeddings=rand_vecs(2), routes=["r1", "r1"], utterances=["hello", "hi"]
        )
        assert len(idx.get_utterances()) == 2

    def test_add_injects_namespace_payload(self):
        idx = make_index(namespace="org-ns")
        idx.add(embeddings=rand_vecs(1), routes=["r"], utterances=["test"])
        records, _ = idx.client.scroll(idx.index_name, with_payload=True, limit=10)
        assert records[0].payload["namespace"] == "org-ns"

    def test_add_no_namespace_payload_key_absent(self):
        idx = make_index()
        idx.add(embeddings=rand_vecs(1), routes=["r"], utterances=["test"])
        records, _ = idx.client.scroll(idx.index_name, with_payload=True, limit=10)
        assert "namespace" not in records[0].payload

    def test_deterministic_uuid_without_namespace(self):
        expected = str(uuid.uuid5(uuid.NAMESPACE_DNS, "r:utt"))
        idx = make_index()
        idx.add(embeddings=rand_vecs(1), routes=["r"], utterances=["utt"])
        records, _ = idx.client.scroll(idx.index_name, with_payload=True, limit=10)
        assert str(records[0].id) == expected

    def test_deterministic_uuid_with_namespace(self):
        ns = "org-abc"
        expected = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{ns}:r:utt"))
        idx = make_index(namespace=ns)
        idx.add(embeddings=rand_vecs(1), routes=["r"], utterances=["utt"])
        records, _ = idx.client.scroll(idx.index_name, with_payload=True, limit=10)
        assert str(records[0].id) == expected

    def test_namespace_uuid_differs_from_plain(self):
        assert str(uuid.uuid5(uuid.NAMESPACE_DNS, "r:utt")) != str(
            uuid.uuid5(uuid.NAMESPACE_DNS, "org-x:r:utt")
        )

    def test_different_namespaces_produce_different_uuids(self):
        uuid_a = str(uuid.uuid5(uuid.NAMESPACE_DNS, "org-a:r:utt"))
        uuid_b = str(uuid.uuid5(uuid.NAMESPACE_DNS, "org-b:r:utt"))
        assert uuid_a != uuid_b

    def test_upsert_idempotent(self):
        idx = make_index()
        idx.add(embeddings=rand_vecs(1), routes=["r"], utterances=["hello"])
        idx.add(embeddings=rand_vecs(1), routes=["r"], utterances=["hello"])
        assert len(idx.get_utterances()) == 1


# ---------------------------------------------------------------------------
# get_utterances — with and without namespace (shared in-memory client)
# ---------------------------------------------------------------------------


class TestGetUtterances:
    def test_returns_empty_for_missing_collection(self):
        idx = make_index()  # no namespace
        assert idx.get_utterances() == []

    def test_returns_all_points_without_namespace(self):
        idx = make_index()  # no namespace — no filter applied
        idx.add(rand_vecs(3), ["r1", "r1", "r2"], ["a", "b", "c"])
        assert len(idx.get_utterances()) == 3

    def test_namespace_filters_results(self, shared_pair):
        idx_a = shared_pair("org-a")
        idx_b = shared_pair("org-b")

        idx_a.add(rand_vecs(2), ["route-a", "route-a"], ["a1", "a2"])
        idx_b.add(rand_vecs(1), ["route-b"], ["b1"])

        a_utts = idx_a.get_utterances()
        b_utts = idx_b.get_utterances()

        assert len(a_utts) == 2
        assert all(u.route == "route-a" for u in a_utts)
        assert len(b_utts) == 1
        assert b_utts[0].route == "route-b"

    def test_decoy_route_not_visible_across_namespaces(self, shared_pair):
        idx_a = shared_pair("org-a")
        idx_b = shared_pair("org-b")

        idx_a.add(rand_vecs(3), ["billing"] * 3, ["u1", "u2", "u3"])
        idx_b.add(rand_vecs(2), ["decoy"] * 2, ["d1", "d2"])

        routes_seen = {u.route for u in idx_a.get_utterances()}
        assert "decoy" not in routes_seen
        assert "billing" in routes_seen


# ---------------------------------------------------------------------------
# query — with and without namespace (shared in-memory client)
# ---------------------------------------------------------------------------


class TestQuery:
    def test_query_returns_results(self):
        idx = make_index()
        idx.add(rand_vecs(3), ["r1", "r1", "r2"], ["a", "b", "c"])
        scores, routes = idx.query(vector=np.array(rand_vecs(1)[0]), top_k=2)
        assert len(scores) == 2
        assert len(routes) == 2

    @pytest.mark.parametrize("stored", list(Metric), ids=lambda m: m.value)
    @pytest.mark.parametrize("passed", list(Metric), ids=lambda m: m.value)
    def test_scores_follow_the_metric_of_the_collection(
        self, stored, passed, shared_pair
    ):
        writer, reader = shared_pair(None), shared_pair(None)
        writer.metric, reader.metric = stored, passed
        vecs = rand_vecs(2)
        writer.add(vecs, ["r1", "r2"], ["a", "b"])

        scores, routes = reader.query(vector=np.array(vecs[0]), top_k=2)

        assert max(zip(scores, routes)) == (pytest.approx(1.0, abs=1e-3), "r1")

    def test_a_recreated_collection_is_scored_by_its_new_metric(self):
        idx = make_index()
        vecs = rand_vecs(2)
        for metric in (Metric.EUCLIDEAN, Metric.COSINE, Metric.MANHATTAN):
            idx.metric = metric
            idx.add(vecs, ["r1", "r2"], ["a", "b"])
            scores, routes = idx.query(vector=np.array(vecs[0]), top_k=2)
            assert routes[int(np.argmax(scores))] == "r1"
            idx.delete_index()

    def test_query_scoped_to_namespace(self, shared_pair):
        idx_a = shared_pair("org-a")
        idx_b = shared_pair("org-b")

        idx_a.add(rand_vecs(2), ["route-a", "route-a"], ["u1", "u2"])
        idx_b.add(rand_vecs(2), ["route-b", "route-b"], ["u3", "u4"])

        _, routes = idx_a.query(vector=np.array(rand_vecs(1)[0]), top_k=5)
        assert all(r == "route-a" for r in routes)

    def test_route_filter_with_namespace(self, shared_pair):
        idx = shared_pair("org-f")
        idx.add(
            rand_vecs(4),
            ["billing", "billing", "support", "support"],
            ["u1", "u2", "u3", "u4"],
        )
        _, routes = idx.query(
            vector=np.array(rand_vecs(1)[0]), top_k=5, route_filter=["billing"]
        )
        assert all(r == "billing" for r in routes)

    def test_query_does_not_return_other_namespace(self, shared_pair):
        idx_a = shared_pair("org-a")
        idx_b = shared_pair("org-b")

        idx_a.add(rand_vecs(2), ["route-a"] * 2, ["u1", "u2"])
        idx_b.add(rand_vecs(3), ["route-b"] * 3, ["u3", "u4", "u5"])

        _, routes = idx_a.query(vector=np.array(rand_vecs(1)[0]), top_k=10)
        assert "route-b" not in routes


# ---------------------------------------------------------------------------
# delete — with and without namespace (shared in-memory client)
# ---------------------------------------------------------------------------


class TestDelete:
    def test_delete_removes_route(self):
        idx = make_index()
        idx.add(rand_vecs(3), ["r1", "r1", "r2"], ["a", "b", "c"])
        idx.delete("r1")
        utterances = idx.get_utterances()
        assert all(u.route != "r1" for u in utterances)
        assert len(utterances) == 1

    def test_delete_scoped_to_namespace(self, shared_pair):
        idx_a = shared_pair("org-a")
        idx_b = shared_pair("org-b")

        idx_a.add(rand_vecs(2), ["r", "r"], ["a1", "a2"])
        idx_b.add(rand_vecs(2), ["r", "r"], ["b1", "b2"])

        idx_a.delete("r")

        assert idx_a.get_utterances() == []
        assert len(idx_b.get_utterances()) == 2  # unaffected

    def test_delete_all_removes_every_record(self):
        idx = make_index()
        idx.add(rand_vecs(3), ["r1", "r1", "r2"], ["a", "b", "c"])

        idx.delete_all()

        assert idx.get_utterances() == []
        assert len(idx) == 0
        assert idx.is_ready()  # the collection is kept

    def test_delete_all_scoped_to_namespace(self, shared_pair):
        idx_a = shared_pair("org-a")
        idx_b = shared_pair("org-b")

        idx_a.add(rand_vecs(2), ["r1", "r2"], ["a1", "a2"])
        idx_b.add(rand_vecs(2), ["r1", "r2"], ["b1", "b2"])

        idx_a.delete_all()

        assert idx_a.get_utterances() == []
        assert len(idx_b.get_utterances()) == 2  # unaffected

    def test_delete_all_before_first_add_is_a_noop(self):
        idx = make_index()
        idx.delete_all()
        assert not idx.is_ready()


# ---------------------------------------------------------------------------
# async paths — with and without namespace (shared in-memory client)
# aclient is None for in-memory Qdrant; async operations fall back to sync.
# This still exercises every async code path and the namespace logic.
# ---------------------------------------------------------------------------


class TestAsync:
    @pytest.mark.asyncio
    async def test_aadd_writes_points(self):
        idx = make_index()  # no namespace
        await idx.aadd(rand_vecs(2), ["r", "r"], ["x", "y"])
        assert len(await idx.aget_utterances()) == 2

    @pytest.mark.asyncio
    async def test_ais_ready_matches_is_ready_in_memory(self):
        idx = make_index()
        assert await idx.ais_ready() == idx.is_ready()
        await idx.aadd(rand_vecs(2), ["r", "r"], ["x", "y"])
        assert idx.is_ready()
        assert await idx.ais_ready()

    @pytest.mark.asyncio
    async def test_adelete_removes_route(self):
        idx = make_index()  # no namespace
        await idx.aadd(rand_vecs(3), ["r1", "r1", "r2"], ["a", "b", "c"])
        await idx.adelete("r1")
        utts = await idx.aget_utterances()
        assert all(u.route != "r1" for u in utts)
        assert len(utts) == 1

    @pytest.mark.asyncio
    async def test_aquery_returns_results(self):
        idx = make_index()  # no namespace
        await idx.aadd(rand_vecs(3), ["r1", "r1", "r2"], ["a", "b", "c"])
        scores, routes = await idx.aquery(vector=np.array(rand_vecs(1)[0]), top_k=2)
        assert len(scores) == 2
        assert len(routes) == 2

    @pytest.mark.asyncio
    async def test_aquery_scores_by_the_metric_of_the_collection(self):
        idx = make_index()
        idx.metric = Metric.EUCLIDEAN
        vecs = rand_vecs(2)
        idx.add(vecs, ["r1", "r2"], ["a", "b"])
        # a server's async client, answered by the in-memory one
        idx.metric = Metric.COSINE
        idx.aclient = MagicMock()
        idx.aclient.query_points = AsyncMock(side_effect=idx.client.query_points)
        idx.aclient.get_collection = AsyncMock(side_effect=idx.client.get_collection)

        for _ in range(2):
            scores, routes = await idx.aquery(vector=np.array(vecs[0]), top_k=2)
            assert routes[int(np.argmax(scores))] == "r1"
        # the metric is read once, not on every query
        idx.aclient.get_collection.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_aadd_injects_namespace_payload(self):
        idx = make_index(namespace="org-ns")
        await idx.aadd(rand_vecs(1), ["r"], ["test"])
        records, _ = idx.client.scroll(idx.index_name, with_payload=True, limit=10)
        assert records[0].payload["namespace"] == "org-ns"

    @pytest.mark.asyncio
    async def test_aadd_namespace_isolation(self, shared_pair):
        idx_a = shared_pair("org-a")
        idx_b = shared_pair("org-b")

        await idx_a.aadd(rand_vecs(2), ["ra", "ra"], ["a1", "a2"])
        await idx_b.aadd(rand_vecs(1), ["rb"], ["b1"])

        assert len(await idx_a.aget_utterances()) == 2
        assert len(await idx_b.aget_utterances()) == 1

    @pytest.mark.asyncio
    async def test_adelete_scoped_to_namespace(self, shared_pair):
        idx_a = shared_pair("org-a")
        idx_b = shared_pair("org-b")

        await idx_a.aadd(rand_vecs(2), ["r", "r"], ["a1", "a2"])
        await idx_b.aadd(rand_vecs(2), ["r", "r"], ["b1", "b2"])

        await idx_a.adelete("r")

        assert await idx_a.aget_utterances() == []
        assert len(await idx_b.aget_utterances()) == 2  # unaffected

    @pytest.mark.asyncio
    async def test_aquery_scoped_to_namespace(self, shared_pair):
        idx_a = shared_pair("org-a")
        idx_b = shared_pair("org-b")

        await idx_a.aadd(rand_vecs(2), ["ra", "ra"], ["a1", "a2"])
        await idx_b.aadd(rand_vecs(2), ["rb", "rb"], ["b1", "b2"])

        _, routes = await idx_a.aquery(vector=np.array(rand_vecs(1)[0]), top_k=5)
        assert all(r == "ra" for r in routes)

    @pytest.mark.asyncio
    async def test_aquery_does_not_return_other_namespace(self, shared_pair):
        idx_a = shared_pair("org-a")
        idx_b = shared_pair("org-b")

        await idx_a.aadd(rand_vecs(2), ["route-a"] * 2, ["u1", "u2"])
        await idx_b.aadd(rand_vecs(3), ["route-b"] * 3, ["u3", "u4", "u5"])

        _, routes = await idx_a.aquery(vector=np.array(rand_vecs(1)[0]), top_k=10)
        assert "route-b" not in routes


# ---------------------------------------------------------------------------
# A failed read is not an empty index
# ---------------------------------------------------------------------------


class TestScrollFailureIsNotEmptiness:
    """A scroll that fails must not be reported as a collection with nothing in it.

    ``_get_all`` is what ``get_utterances`` reads, and a router running with
    ``auto_sync="remote"`` deletes every local utterance that is absent from the remote
    reply. So an empty answer given for the wrong reason removes the user's routes.
    """

    def test_empty_collection_still_returns_empty(self):
        """The case the removed handler claimed to cover is handled without it.

        An empty collection never raised: ``collection_exists`` is checked first, and a
        scroll over a collection with no points returns no records.
        """
        idx = make_index()
        idx.add(rand_vecs(1), ["r"], ["u"])
        idx.delete("r")

        ids, metadata = idx._get_all(include_metadata=True)

        assert ids == []
        assert metadata == []

    def test_get_all_raises_when_the_scroll_fails(self):
        """A failing scroll surfaces instead of answering "empty"."""
        idx = make_index()
        idx.add(rand_vecs(2), ["r", "r"], ["u1", "u2"])

        def boom(*args, **kwargs):
            raise ValueError("Unexpected response from Qdrant")

        idx.client.scroll = boom

        with pytest.raises(ValueError, match="Unexpected response"):
            idx._get_all(include_metadata=True)

    @pytest.mark.asyncio
    async def test_async_get_all_raises_when_the_scroll_fails(self):
        """Same contract on the async path, which is the one auto_sync uses."""
        idx = make_index()
        idx.add(rand_vecs(2), ["r", "r"], ["u1", "u2"])

        async def boom(*args, **kwargs):
            raise ValueError("Unexpected response from Qdrant")

        async def exists(*args, **kwargs):
            return True

        idx.aclient = idx.client
        idx.aclient.scroll = boom
        idx.aclient.collection_exists = exists

        with pytest.raises(ValueError, match="Unexpected response"):
            await idx._async_get_all(include_metadata=True)


# ---------------------------------------------------------------------------
# Readiness
# ---------------------------------------------------------------------------


class TestReadiness:
    """ais_ready() and is_ready() must give the same answer for the same backend state."""

    def test_is_ready_raises_when_qdrant_is_unreachable(self):
        idx = make_index()
        idx.client = MagicMock()
        idx.client.collection_exists.side_effect = ConnectionError("qdrant unreachable")
        with pytest.raises(ConnectionError):
            idx.is_ready()

    @pytest.mark.asyncio
    async def test_ais_ready_raises_when_qdrant_is_unreachable(self):
        idx = make_index()
        idx.aclient = MagicMock()
        idx.aclient.collection_exists = AsyncMock(
            side_effect=ConnectionError("qdrant unreachable")
        )
        with pytest.raises(ConnectionError):
            await idx.ais_ready()

    @pytest.mark.asyncio
    async def test_ais_ready_reports_whether_the_collection_exists(self):
        idx = make_index()
        idx.aclient = MagicMock()
        idx.aclient.collection_exists = AsyncMock(return_value=True)
        assert await idx.ais_ready() is True
        idx.aclient.collection_exists = AsyncMock(return_value=False)
        assert await idx.ais_ready() is False


def test_sync_writes_wait_until_they_are_applied(mocker):
    # upload_collection defaults to wait=False, which lets a read straight after a
    # write see the old payload on a Qdrant server
    idx = make_index()
    upload = mocker.spy(idx.client, "upload_collection")
    delete = mocker.spy(idx.client, "delete")

    idx.add(embeddings=rand_vecs(2), routes=["a", "b"], utterances=["x", "y"])
    idx.delete("a")

    assert upload.call_args.kwargs["wait"] is True
    # delete waits unless told not to
    assert delete.call_args.kwargs.get("wait", True) is True


class OldQuery(QdrantIndex):
    """overrides query with 1.x's signature, its own parameter names and all."""

    def query(self, v, k=5, f=None):
        return super().query(vector=v, top_k=k, route_filter=f)


@pytest.mark.parametrize("matches", [False, True])
def test_an_in_memory_index_that_overrides_query_works_async(matches):
    import asyncio

    idx = OldQuery(index_name=f"test-{uuid.uuid4().hex[:8]}", dimensions=DIMS)
    idx.add(embeddings=rand_vecs(1), routes=["a"], utterances=["x"])
    result = asyncio.run(
        idx.aquery(vector=np.array(rand_vecs(1)[0]), top_k=1, return_utterances=matches)
    )
    assert len(result) == 2  # it can't return utterances, so it doesn't
    assert list(result[1]) == ["a"]


def test_len_and_describe_count_only_the_namespace(shared_pair):
    tenant_a, tenant_b = shared_pair("a"), shared_pair("b")
    tenant_a.add(embeddings=rand_vecs(1), routes=["r"], utterances=["x"])
    tenant_b.add(embeddings=rand_vecs(2), routes=["r", "r"], utterances=["y", "z"])

    assert len(tenant_a) == tenant_a.describe().vectors == 1
    assert len(tenant_b) == tenant_b.describe().vectors == 2
    # without a namespace the whole collection is counted
    everything = shared_pair(None)
    assert len(everything) == everything.describe().vectors == 3
