from typing import Tuple

import numpy as np
from numpy.linalg import norm


def similarity_matrix(xq: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Compute the similarity scores between a query vector and a set of vectors.

    :param xq: A query vector (1d ndarray)
    :param index: A set of vectors.
    :return: The similarity between the query vector and the set of vectors.
    :rtype: np.ndarray
    """

    index_norm = norm(index, axis=1)
    xq_norm = norm(xq.T)
    dot = np.dot(index, xq.T)
    denom = index_norm * xq_norm
    # a zero vector has no direction: score it 0, as NaN would rank above any match
    return np.divide(
        dot,
        denom,
        out=np.zeros(dot.shape, dtype=np.result_type(dot, denom)),
        where=denom != 0,
    )


def _validate_top_k(top_k: int | None, allow_none: bool = False) -> None:
    """Validate a top_k value before an index performs a query."""
    if top_k is None:
        if not allow_none:
            raise ValueError(
                "top_k=None is only supported by LocalIndex and HybridLocalIndex; "
                "this index requires a positive integer."
            )
        return
    if top_k < 1:
        raise ValueError(
            "top_k must be at least 1; use top_k=None to return all results "
            "on local indexes."
        )


def top_scores(sim: np.ndarray, top_k: int | None = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Get the top scores and indices from a similarity matrix.

    :param sim: A similarity matrix.
    :param top_k: The number of top scores to get, or None for every result.
    :return: The top scores and indices.
    :rtype: Tuple[np.ndarray, np.ndarray]
    """
    _validate_top_k(top_k, allow_none=True)
    if top_k is None and sim.shape[0] == 0:
        return sim, np.array([], dtype=int)
    effective_top_k = sim.shape[0] if top_k is None else min(top_k, sim.shape[0])
    idx = np.argpartition(sim, -effective_top_k)[-effective_top_k:]
    scores = sim[idx]
    # np.argpartition only guarantees the correct top-k set, not their order,
    # so sort the selected results ascending by score before returning.
    order = np.argsort(scores)
    scores = scores[order]
    idx = idx[order]

    return scores, idx
