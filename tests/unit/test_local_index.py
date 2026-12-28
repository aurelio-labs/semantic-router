import numpy as np
import pytest

from semantic_router.index.hybrid_local import HybridLocalIndex
from semantic_router.index.local import LocalIndex
from semantic_router.schema import SparseEmbedding


class TestLocalIndex:
    def test_local_index_add_metadata_length_mismatch(self):
        index = LocalIndex()
        with pytest.raises(
            ValueError,
            match=r"metadata_list length \(1\) must match embeddings length \(2\)",
        ):
            index.add(
                embeddings=[[1.0, 0.0], [0.0, 1.0]],
                routes=["a", "b"],
                utterances=["one", "two"],
                metadata_list=[{"source": "one"}],
            )

    def test_local_index_add_matching_metadata(self):
        index = LocalIndex()
        index.add(
            embeddings=[[1.0, 0.0], [0.0, 1.0]],
            routes=["a", "b"],
            utterances=["one", "two"],
            metadata_list=[{"source": "one"}, {"source": "two"}],
        )
        assert len(index) == 2
        utterances = index.get_utterances()
        assert len(utterances) == 2
        assert utterances[0].metadata == {"source": "one"}
        assert utterances[1].metadata == {"source": "two"}

    def test_adding_a_pair_again_replaces_it(self):
        index = LocalIndex()
        index.add(
            embeddings=[[1.0, 0.0], [0.0, 1.0]],
            routes=["a", "b"],
            utterances=["one", "two"],
            metadata_list=[{"v": 1}, {"v": 1}],
        )
        index.add(
            embeddings=[[0.6, 0.8]],
            routes=["a"],
            utterances=["one"],
            metadata_list=[{"v": 2}],
        )
        assert len(index) == 2
        assert [u.metadata for u in index.get_utterances()] == [{"v": 2}, {"v": 1}]
        assert index.index.tolist()[0] == [0.6, 0.8]


def hybrid_index() -> HybridLocalIndex:
    index = HybridLocalIndex()
    index.add(
        embeddings=[[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]],
        routes=["a", "b", "c"],
        utterances=["one", "two", "three"],
        sparse_embeddings=[
            SparseEmbedding.from_dict({0: 1.0}),
            SparseEmbedding.from_dict({1: 1.0}),
            SparseEmbedding.from_dict({2: 1.0}),
        ],
    )
    return index


def hybrid_query(index: HybridLocalIndex, dense, sparse: dict, alpha: float):
    """query the way IndexedRouter does: alpha on dense, the rest on sparse"""
    scores, routes = index.query(
        vector=np.array(dense) * alpha,
        sparse_vector={k: v * (1 - alpha) for k, v in sparse.items()},
        top_k=3,
    )
    return dict(zip(routes, scores.tolist()))


class TestHybridLocalIndex:
    def test_alpha_weights_the_dense_side(self):
        index = hybrid_index()
        low = hybrid_query(index, [1.0, 0.0], {1: 1.0}, alpha=0.2)
        high = hybrid_query(index, [1.0, 0.0], {1: 1.0}, alpha=0.8)
        # route a matches on dense only, so its score is alpha * cos = alpha
        assert low["a"] == pytest.approx(0.2)
        assert high["a"] == pytest.approx(0.8)
        # route b matches on sparse only, so its score is 1 - alpha
        assert low["b"] == pytest.approx(0.8)
        assert high["b"] == pytest.approx(0.2)

    def test_zero_norm_row_does_not_outrank_match(self):
        index = hybrid_index()
        index.add(
            embeddings=[[0.0, 0.0]],
            routes=["z"],
            utterances=["zero"],
            sparse_embeddings=[SparseEmbedding.from_dict({3: 1.0})],
        )
        scores = hybrid_query(index, [1.0, 0.0], {0: 1.0}, alpha=0.5)
        assert scores.get("z", 0.0) == 0.0
        assert scores["a"] == pytest.approx(1.0)

    def test_scores_stay_at_or_below_one_with_unit_norm_inputs(self):
        index = hybrid_index()
        for alpha in (0.0, 0.3, 0.5, 1.0):
            # a query identical to record c on both sides is the best possible match
            scores = hybrid_query(index, [0.6, 0.8], {2: 1.0}, alpha=alpha)
            assert max(scores.values()) == pytest.approx(1.0)
            assert all(s <= 1.0 + 1e-9 for s in scores.values())

    def test_stores_metadata(self):
        index = HybridLocalIndex()
        index.add(
            embeddings=[[1.0, 0.0]],
            routes=["a"],
            utterances=["one"],
            metadata_list=[{"sr_description": "A", "team": "x"}],
            sparse_embeddings=[SparseEmbedding.from_dict({0: 1.0})],
        )
        (route,) = index.get_routes()
        assert route.description == "A"
        assert route.metadata == {"team": "x"}

    def test_delete_keeps_sparse_rows_aligned(self):
        index = hybrid_index()
        index.delete("a")
        assert len(index.sparse_index or []) == len(index) == 2
        # the sparse side of b still lines up with b after a's row is gone
        scores = hybrid_query(index, [0.0, 0.0], {1: 1.0}, alpha=0.0)
        assert max(scores, key=lambda r: scores[r]) == "b"

    def test_adding_a_pair_again_replaces_its_sparse_row(self):
        index = hybrid_index()
        index.add(
            embeddings=[[1.0, 0.0]],
            routes=["a"],
            utterances=["one"],
            sparse_embeddings=[SparseEmbedding.from_dict({5: 1.0})],
        )
        assert len(index) == len(index.sparse_index or []) == 3
        scores = hybrid_query(index, [0.0, 0.0], {5: 1.0}, alpha=0.0)
        assert scores["a"] == pytest.approx(1.0)


def local_index() -> LocalIndex:
    index = LocalIndex()
    index.add(
        embeddings=[[1.0, 0.0], [0.8, 0.2], [0.2, 0.8], [0.0, 1.0]],
        routes=["a", "b", "a", "c"],
        utterances=["a0", "b0", "a1", "c0"],
    )
    return index


def top_k_kwargs(index, top_k, route_filter=None) -> dict:
    kwargs = {
        "vector": np.array([1.0, 0.0]),
        "top_k": top_k,
        "route_filter": route_filter,
        "return_utterances": True,
    }
    if isinstance(index, HybridLocalIndex):
        kwargs["sparse_vector"] = {0: 1.0}
    return kwargs


def assert_same_query_results(actual, expected):
    np.testing.assert_array_equal(actual[0], expected[0])
    assert actual[1] == expected[1]
    assert actual[2] == expected[2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "factory", [local_index, hybrid_index], ids=lambda f: f.__name__
)
async def test_top_k_none_matches_a_full_positive_budget(factory):
    index = factory()
    expected = index.query(**top_k_kwargs(index, len(index)))

    results = (
        index.query(**top_k_kwargs(index, None)),
        await index.aquery(**top_k_kwargs(index, None)),
    )

    for result in results:
        assert_same_query_results(result, expected)


@pytest.mark.asyncio
async def test_local_top_k_none_matches_a_full_positive_budget_with_a_filter():
    index = local_index()
    expected = index.query(**top_k_kwargs(index, len(index), ["a"]))

    results = (
        index.query(**top_k_kwargs(index, None, ["a"])),
        await index.aquery(**top_k_kwargs(index, None, ["a"])),
    )

    for result in results:
        assert_same_query_results(result, expected)
        assert len(result[0]) == 2


@pytest.mark.asyncio
async def test_hybrid_top_k_none_keeps_route_filter_unsupported():
    index = hybrid_index()
    kwargs = top_k_kwargs(index, None, ["a"])

    with pytest.raises(ValueError, match="Route filter is not supported"):
        index.query(**kwargs)
    with pytest.raises(ValueError, match="Route filter is not supported"):
        await index.aquery(**kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "factory", [local_index, hybrid_index], ids=lambda f: f.__name__
)
@pytest.mark.parametrize("route_filter", [None, ["a"]], ids=["all", "filtered"])
@pytest.mark.parametrize("top_k", [0, -1])
async def test_local_indexes_reject_top_k_below_one(factory, route_filter, top_k):
    index = factory()
    kwargs = top_k_kwargs(index, top_k, route_filter)

    with pytest.raises(ValueError, match="top_k must be at least 1; use top_k=None"):
        index.query(**kwargs)
    with pytest.raises(ValueError, match="top_k must be at least 1; use top_k=None"):
        await index.aquery(**kwargs)
