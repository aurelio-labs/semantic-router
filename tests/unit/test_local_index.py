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
    @pytest.mark.parametrize("as_embedding", [True, False])
    def test_query_preserves_sparse_score_and_hit_alignment(self, as_embedding):
        rng = np.random.default_rng(515)
        dense = rng.normal(size=(30, 8))
        compact = [
            SparseEmbedding.from_dict(
                {
                    int(key): value
                    for key, value in zip(rng.permutation(12)[:i], rng.normal(size=i))
                }
            )
            for i in range(11)
        ]
        sparse_rows = [compact[i % len(compact)] for i in range(len(dense))]
        names = [f"route-{i}" for i in range(len(dense))]
        texts = [str(i) for i in range(len(dense))]
        index = HybridLocalIndex()
        index.add(dense.tolist(), names, texts, sparse_embeddings=sparse_rows)
        query = rng.normal(size=dense.shape[1]) * 0.7
        weights = compact[5].to_dict()

        expected = np.dot(dense, query) / np.linalg.norm(dense, axis=1)
        for i, row in enumerate(sparse_rows):
            a, b = weights, row.to_dict()
            if len(a) > len(b):
                a, b = b, a
            expected[i] += sum(a[key] * b.get(key, 0) for key in a)
        picks = np.argpartition(expected, -5)[-5:]

        scores, routes, utterances = index.query(
            query,
            sparse_vector=compact[5] if as_embedding else weights,
            return_utterances=True,
        )
        np.testing.assert_array_equal(scores, expected[picks])
        assert routes == [names[i] for i in picks]
        assert utterances == [texts[i] for i in picks]

    @pytest.mark.asyncio
    async def test_empty_index_sparse_query_and_single_zero_norm(self):
        index = HybridLocalIndex()
        dense = np.array([1.0, 0.0])
        scores, routes, utterances = await index.aquery(
            dense, sparse_vector={}, return_utterances=True
        )
        assert scores.size == 0
        assert routes == utterances == []

        index.add(
            [[0.0, 0.0]],
            ["a"],
            ["one"],
            sparse_embeddings=[SparseEmbedding.from_dict({})],
        )
        with np.errstate(invalid="ignore"):
            scores, routes, utterances = await index.aquery(
                dense, sparse_vector={}, return_utterances=True
            )
        assert scores.shape == (1,)
        assert np.isnan(scores[0])
        assert routes == ["a"]
        assert utterances == ["one"]

    def test_query_preserves_missing_nonfinite_product(self):
        index = hybrid_index()
        with np.errstate(invalid="ignore"):
            scores, _ = index.query(
                np.array([0.0, 0.0]),
                sparse_vector=SparseEmbedding.from_dict({99: np.inf}),
                top_k=3,
            )
        assert np.isnan(scores).all()

    def test_rejects_mismatched_sparse_rows_and_dense_query(self):
        index = hybrid_index()
        with pytest.raises(ValueError, match="sparse_embeddings length"):
            index.add([[1.0, 0.0]], ["a"], ["one"], sparse_embeddings=[])
        assert len(index) == 3
        with pytest.raises(ValueError, match="not aligned"):
            index.query(np.ones(3), sparse_vector={})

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
