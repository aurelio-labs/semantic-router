import os
import subprocess
import sys

import numpy as np
import pytest

from semantic_router.encoders import TfidfEncoder
from semantic_router.route import Route


@pytest.fixture
def tfidf_encoder():
    return TfidfEncoder()


class TestTfidfEncoder:
    def test_initialization(self, tfidf_encoder):
        assert tfidf_encoder.word_index == {}
        assert (tfidf_encoder.idf == np.array([])).all()

    def test_fit(self, tfidf_encoder):
        routes = [
            Route(
                name="test_route",
                utterances=["some docs", "and more docs", "and even more docs"],
            )
        ]
        tfidf_encoder.fit(routes)
        assert tfidf_encoder.word_index != {}
        assert not np.array_equal(tfidf_encoder.idf, np.array([]))

    def test_call_method(self, tfidf_encoder):
        routes = [
            Route(
                name="test_route",
                utterances=["some docs", "and more docs", "and even more docs"],
            )
        ]
        tfidf_encoder.fit(routes)
        result = tfidf_encoder(["test"])
        assert isinstance(result, list), "Result should be a list"
        assert all(
            isinstance(sparse_emb.embedding, np.ndarray) for sparse_emb in result
        ), "Each item in result should be an array"

    def test_call_method_no_docs_tfidf_encoder(self, tfidf_encoder):
        with pytest.raises(ValueError):
            tfidf_encoder([])

    def test_call_method_no_word(self, tfidf_encoder):
        routes = [
            Route(
                name="test_route",
                utterances=["some docs", "and more docs", "and even more docs"],
            )
        ]
        tfidf_encoder.fit(routes)
        result = tfidf_encoder(["doc with fake word gta5jabcxyz"])
        assert isinstance(result, list), "Result should be a list"
        assert all(
            isinstance(sparse_emb.embedding, np.ndarray) for sparse_emb in result
        ), "Each item in result should be an array"

    def test_fit_with_strings(self, tfidf_encoder):
        routes = ["test a", "test b", "test c"]
        with pytest.raises(TypeError):
            tfidf_encoder.fit(routes)

    def test_call_method_with_uninitialized_model(self, tfidf_encoder):
        with pytest.raises(ValueError):
            tfidf_encoder(["test"])

    def test_compute_tf_no_word_index(self, tfidf_encoder):
        with pytest.raises(ValueError, match="Word index is not initialized."):
            tfidf_encoder._compute_tf(["some docs"])

    def test_compute_tf_with_word_in_word_index(self, tfidf_encoder):
        routes = [
            Route(
                name="test_route",
                utterances=["some docs", "and more docs", "and even more docs"],
            )
        ]
        tfidf_encoder.fit(routes)
        tf = tfidf_encoder._compute_tf(["some docs"])
        assert tf.shape == (1, len(tfidf_encoder.word_index))

    def test_compute_idf_no_word_index(self, tfidf_encoder):
        with pytest.raises(ValueError, match="Word index is not initialized."):
            tfidf_encoder._compute_idf(["some docs"])

    def test_out_of_vocabulary_query_has_no_nan(self, tfidf_encoder):
        routes = [
            Route(
                name="test_route",
                utterances=["some docs", "and more docs", "and even more docs"],
            )
        ]
        tfidf_encoder.fit(routes)
        result = tfidf_encoder(["docs", "gta5jabcxyz", "zzz qqq"])
        assert len(result) == 3
        for sparse_emb in result:
            assert not np.isnan(sparse_emb.embedding).any()
        assert result[1].to_dict() == {0: 0.0}
        assert result[2].to_dict() == {0: 0.0}

    def test_idf_is_positive_for_a_word_in_every_utterance(self, tfidf_encoder):
        routes = [
            Route(
                name="test_route",
                utterances=["some docs", "and more docs", "and even more docs"],
            )
        ]
        tfidf_encoder.fit(routes)
        # "docs" is in all three utterances
        assert tfidf_encoder.idf[tfidf_encoder.word_index["docs"]] > 0
        assert (tfidf_encoder.idf > 0).all()

    def test_scores_are_bounded_to_unit_interval(self, tfidf_encoder):
        utterances = ["some docs", "and more docs", "and even more docs", "docs docs"]
        tfidf_encoder.fit([Route(name="test_route", utterances=utterances)])
        docs = tfidf_encoder(utterances)
        queries = tfidf_encoder(["more docs", "even more", "docs"])

        def dot(a, b):
            b_dict = b.to_dict()
            return sum(v * b_dict.get(i, 0.0) for i, v in a.to_dict().items())

        scores = [dot(q, d) for q in queries for d in docs]
        assert min(scores) >= 0.0
        assert max(scores) <= 1.0 + 1e-9
        # an utterance scores exactly 1 against itself
        for d in docs:
            assert dot(d, d) == pytest.approx(1.0)

    def test_unseen_words_count_in_the_length_of_the_query(self, tfidf_encoder):
        tfidf_encoder.fit(
            [Route(name="billing", utterances=["i want a refund", "a wrong charge"])]
        )
        alone, mixed, repeated = (
            e.to_dict() for e in tfidf_encoder(["refund", "refund zebra", "refund z z"])
        )
        refund = tfidf_encoder.word_index["refund"]
        # smoothed idf over 2 utterances: "refund" is in one, "zebra" and "z" in none
        seen, unseen = np.log(3 / 2) + 1, np.log(3 / 1) + 1
        assert alone == {refund: pytest.approx(1.0)}
        assert mixed == {refund: pytest.approx(seen / np.hypot(seen, unseen))}
        assert repeated == {refund: pytest.approx(seen / np.hypot(seen, 2 * unseen))}

    @pytest.mark.parametrize(
        ("utterance", "expected_words"),
        [
            # Arabic comma, question mark and semicolon follow the word without a space
            ("هل عندكم كتب؛ مجلات، صحف؟", ["صحف", "عندكم", "كتب", "مجلات", "هل"]),
            # guillemets and curly quotes around a word
            ("قال «الكتاب» ثم “القلم”", ["القلم", "الكتاب", "ثم", "قال"]),
            # horizontal ellipsis and em dash
            ("end… “quote” done—", ["done", "end", "quote"]),
        ],
    )
    def test_unicode_punctuation_is_not_part_of_a_word(
        self, tfidf_encoder, utterance, expected_words
    ):
        tfidf_encoder.fit([Route(name="test_route", utterances=[utterance])])
        assert sorted(tfidf_encoder.word_index) == expected_words

    def test_arabic_query_matches_a_word_followed_by_a_question_mark(
        self, tfidf_encoder
    ):
        tfidf_encoder.fit(
            [
                Route(name="books", utterances=["أين الكتاب؟", "أريد الكتاب الجديد"]),
                Route(name="chat", utterances=["مرحبا بك"]),
            ]
        )
        query = tfidf_encoder(["الكتاب"])[0]
        document = tfidf_encoder(["أين الكتاب؟"])[0]
        shared = query.embedding[:, 0].tolist()
        assert set(shared) <= set(document.embedding[:, 0].tolist())
        assert len(shared) == 1


def test_word_index_is_the_same_in_every_process():
    """Word ids end up in remote indexes, so they must not depend on the
    PYTHONHASHSEED of the process that fitted the encoder."""
    code = (
        "from semantic_router.encoders import TfidfEncoder\n"
        "from semantic_router.route import Route\n"
        "enc = TfidfEncoder()\n"
        "enc.fit([Route(name='a', utterances=['the quick brown fox', 'jumps over',"
        " 'the lazy dog', 'hello world', 'pack my box with five dozen jugs'])])\n"
        "print(enc.word_index)\n"
    )
    indexes = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ["0", "1", "2", "3"]
    }
    assert len(indexes) == 1, indexes
