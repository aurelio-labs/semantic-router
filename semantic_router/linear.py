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


def top_scores(sim: np.ndarray, top_k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Get the top scores and indices from a similarity matrix.

    :param sim: A similarity matrix.
    :param top_k: The number of top scores to get.
    :return: The top scores and indices.
    :rtype: Tuple[np.ndarray, np.ndarray]
    """
    top_k = min(top_k, sim.shape[0])
    idx = np.argpartition(sim, -top_k)[-top_k:]
    scores = sim[idx]
    # np.argpartition only guarantees the correct top-k set, not their order,
    # so sort the selected results ascending by score before returning.
    order = np.argsort(scores)
    scores = scores[order]
    idx = idx[order]

    return scores, idx
