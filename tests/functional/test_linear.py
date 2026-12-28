import numpy as np
import pytest

from semantic_router.linear import similarity_matrix, top_scores


@pytest.fixture
def ident_vector():
    return np.identity(10)[0]


@pytest.fixture
def test_index():
    return np.array([[3, 0, 0], [2, 1, 0], [0, 1, 0]])


def test_similarity_matrix__dimensionality():
    """Test that the similarity matrix is square."""
    xq = np.random.random((10,))  # 10-dimensional embedding vector
    index = np.random.random((100, 10))
    S = similarity_matrix(xq, index)
    assert S.shape == (100,)


def test_similarity_matrix__is_norm_max(ident_vector):
    """
    Using identical vectors should yield a maximum similarity of 1
    """
    index = np.repeat(np.atleast_2d(ident_vector), 3, axis=0)
    sim = similarity_matrix(ident_vector, index)
    assert sim.max() == 1.0


def test_similarity_matrix__is_norm_min(ident_vector):
    """
    Using orthogonal vectors should yield a minimum similarity of 0
    """
    orth_v = np.roll(np.atleast_2d(ident_vector), 1)
    index = np.repeat(orth_v, 3, axis=0)
    sim = similarity_matrix(ident_vector, index)
    assert sim.min() == 0.0


def test_top_scores__is_sorted(test_index):
    """
    Test that the top_scores function returns a sorted list of scores.
    """

    xq = test_index[0]  # should have max similarity

    sim = similarity_matrix(xq, test_index)
    _, idx = top_scores(sim, 3)

    # Scores and indexes should be sorted ascending
    assert np.array_equal(idx, np.array([2, 1, 0]))


def test_top_scores__scores(test_index):
    """
    Test that for a known vector and a known index, the top_scores function
    returns exactly the expected scores.
    """
    xq = test_index[0]  # should have max similarity

    sim = similarity_matrix(xq, test_index)
    scores, _ = top_scores(sim, 3)

    # Scores and indexes should be sorted ascending
    assert np.allclose(scores, np.array([0.0, 0.89442719, 1.0]))


def test_top_scores_returns_sorted_ascending():
    # argpartition selects the top-k set but not in order; a general (>3 element)
    # input must still come out sorted ascending by score.
    sim = np.array([0.1, 0.9, 0.5, 0.3, 0.7])  # top-3: 0.5(i2), 0.7(i4), 0.9(i1)
    scores, idx = top_scores(sim, top_k=3)
    assert np.allclose(scores, np.array([0.5, 0.7, 0.9])), f"scores={scores}"
    assert np.array_equal(idx, np.array([2, 4, 1])), f"idx={idx}"


def test_similarity_matrix__zero_norm_index_row_does_not_outrank_match():
    # a zero row has no direction: it must score 0, not NaN, which argpartition
    # would rank above every real similarity
    xq = np.array([1.0, 0.0])
    index = np.array([[1.0, 0.0], [0.0, 0.0]])
    sim = similarity_matrix(xq, index)
    assert np.array_equal(sim, np.array([1.0, 0.0]))
    scores, idx = top_scores(sim, top_k=1)
    assert np.array_equal(scores, np.array([1.0]))
    assert np.array_equal(idx, np.array([0]))


def test_similarity_matrix__zero_norm_query():
    sim = similarity_matrix(np.zeros(2), np.identity(2))
    assert np.array_equal(sim, np.zeros(2))


def test_similarity_matrix__preserves_float32_dtype():
    xq = np.array([1.0, 0.0], dtype=np.float32)
    index = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    sim = similarity_matrix(xq, index)
    assert sim.dtype == np.float32
    assert np.array_equal(sim, np.array([1.0, 0.0], dtype=np.float32))

    sim_int = similarity_matrix(np.array([1, 0]), np.array([[1, 0], [0, 0]]))
    assert np.issubdtype(sim_int.dtype, np.floating)
    assert np.array_equal(sim_int, np.array([1.0, 0.0]))


def test_top_scores_none_returns_every_result():
    sim = np.array([0.1, 0.9, 0.5, 0.3, 0.7])
    expected_scores, expected_idx = top_scores(sim, top_k=len(sim))

    scores, idx = top_scores(sim, top_k=None)

    np.testing.assert_array_equal(scores, expected_scores)
    np.testing.assert_array_equal(idx, expected_idx)


def test_top_scores_none_returns_an_empty_result_for_an_empty_input():
    scores, idx = top_scores(np.array([]), top_k=None)

    assert scores.shape == (0,)
    assert idx.shape == (0,)
    assert np.issubdtype(idx.dtype, np.integer)


@pytest.mark.parametrize("top_k", [0, -1])
def test_top_scores_rejects_top_k_below_one(top_k):
    with pytest.raises(ValueError, match="top_k must be at least 1; use top_k=None"):
        top_scores(np.array([0.1]), top_k=top_k)
