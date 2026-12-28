"""A hybrid router with a fitted sparse encoder (TF-IDF or BM25) on an index that already holds
routes: reopening, adding and removing keep every stored sparse row valid, never delete
the index, and leave it as it was when encoding fails.

The dense encoder is constant, so on HybridLocalIndex only the sparse side decides a
route. pinecone-local stores records but scores dense values only, so on Pinecone these
tests check the writes, not the routing.
"""

import asyncio
import string

import numpy as np
import pytest

from semantic_router.encoders import BM25Encoder, DenseEncoder, TfidfEncoder
from semantic_router.index import BaseIndex, HybridLocalIndex, PineconeIndex
from semantic_router.route import Route
from semantic_router.routers import IndexedRouter
from semantic_router.tokenizers import BaseTokenizer

ZEBRA = Route(name="existing", utterances=["zebra"])
APPLE = Route(name="new", utterances=["apple"])
MANGO = Route(name="fruit", utterances=["mango"])


class ConstantEncoder(DenseEncoder):
    name: str = "constant"
    fail: bool = False

    def __call__(self, docs):
        if self.fail:
            raise RuntimeError("encoder down")
        return [[1.0, 0.0] for _ in docs]


@pytest.fixture(params=[HybridLocalIndex, PineconeIndex], ids=lambda c: c.__name__)
def index_cls(request):
    return request.param


def reopen(index: BaseIndex, make_index, **kwargs) -> BaseIndex:
    """another handle on the same stored index, as a second process would open it"""
    if isinstance(index, PineconeIndex):
        return make_index(PineconeIndex, name=index.index_name, **kwargs)
    return index


def build(routes, index, encoder=None) -> IndexedRouter:
    return IndexedRouter(
        encoder=encoder or ConstantEncoder(),
        routes=routes,
        index=index,
        sparse_encoder=TfidfEncoder(),
        alpha=0.5,
        confidence_threshold=0.8,
    )


def stored(index: BaseIndex) -> list:
    return sorted(
        (u.route, str(u.utterance), str(u.metadata)) for u in index.get_utterances()
    )


def routes_sparse(router: IndexedRouter) -> bool:
    # only HybridLocalIndex scores sparse vectors locally
    return isinstance(router.index, HybridLocalIndex)


def test_new_routes_on_a_filled_index_reencode_the_stored_rows(index_cls, make_index):
    index = make_index(index_cls)
    build([ZEBRA], index)

    router = build([APPLE], reopen(index, make_index))

    assert {r.name for r in router.routes} == {"existing", "new"}
    assert len(index.get_utterances()) == 2
    if routes_sparse(router):
        # "zebra" was stored under the old vocabulary; a stale row would miss it
        assert router("zebra").name == "existing"
        assert router("apple").name == "new"


@pytest.mark.parametrize("routes", [[ZEBRA, APPLE], [APPLE], []], ids=len)
def test_reopening_with_routes_it_holds_writes_nothing(
    index_cls, make_index, mocker, routes
):
    index = make_index(index_cls)
    build([ZEBRA, APPLE], index)
    add = mocker.spy(index_cls, "add")
    delete = mocker.spy(index_cls, "delete")
    delete_index = mocker.spy(index_cls, "delete_index")

    router = build(routes, reopen(index, make_index))

    assert add.call_count == delete.call_count == delete_index.call_count == 0
    assert len(index.get_utterances()) == 2
    if routes_sparse(router):
        # the refit on the same corpus gives the vocabulary the rows were written with
        assert router("zebra").name == "existing"
        assert router("apple").name == "new"


def test_a_failed_reopen_leaves_the_index_as_it_was(index_cls, make_index, mocker):
    index = make_index(index_cls)
    build([ZEBRA], index)
    before = stored(index)
    delete_index = mocker.spy(index_cls, "delete_index")

    with pytest.raises(RuntimeError, match="encoder down"):
        build([APPLE], reopen(index, make_index), encoder=ConstantEncoder(fail=True))

    assert delete_index.call_count == 0
    assert stored(index) == before
    router = build([], reopen(index, make_index))
    if routes_sparse(router):
        assert router("zebra").name == "existing"


def test_a_failed_add_leaves_the_index_and_the_router_as_they_were(
    index_cls, make_index
):
    router = build([ZEBRA, APPLE], make_index(index_cls))
    before = stored(router.index)

    router.encoder.fail = True
    with pytest.raises(RuntimeError, match="encoder down"):
        router.add(routes=MANGO)
    router.encoder.fail = False

    assert stored(router.index) == before
    assert {r.name for r in router.routes} == {"existing", "new"}
    if routes_sparse(router):
        # the sparse model went back to the one the stored rows were encoded with
        assert router("zebra").name == "existing"
        assert router("apple").name == "new"


def test_add_and_remove_keep_the_sparse_rows_valid(make_index):
    index = make_index(HybridLocalIndex)
    router = build([ZEBRA], index)

    router.add(routes=[APPLE, MANGO])
    router.remove(name="fruit")

    assert router("zebra").name == "existing"
    assert router("apple").name == "new"
    # a new process refits on what is left: its vocabulary must match the stored rows
    reopened = build([], index)
    assert reopened("zebra").name == "existing"
    assert reopened("apple").name == "new"
    assert reopened("mango").name is None


def test_add_and_remove_leave_other_namespaces_alone(make_index):
    a = make_index(PineconeIndex)
    b = make_index(PineconeIndex, name=a.index_name, namespace="other")
    router = build([ZEBRA], a)
    build([MANGO], b)

    router.add(routes=APPLE)
    router.remove(name="new")

    # fresh handles: an old one can keep reading a deleted index's data-plane host
    other = make_index(PineconeIndex, name=a.index_name, namespace="other")
    assert [u.route for u in other.get_utterances()] == ["fruit"]
    same = make_index(PineconeIndex, name=a.index_name)
    assert [u.route for u in same.get_utterances()] == ["existing"]


@pytest.mark.parametrize("how", ["add", "reopen"])
def test_new_fields_on_part_of_a_route_reach_all_its_rows(index_cls, make_index, how):
    index = make_index(index_cls)
    old = Route(name="fruit", utterances=["apple", "mango"], description="old")
    router = build([ZEBRA, old], index)
    changed = Route(name="fruit", utterances=["mango"], description="new")

    if how == "add":
        router.add(routes=changed)
    else:
        router = build([changed], reopen(index, make_index))

    fruit = {r.name: r for r in router.routes}["fruit"]
    assert fruit.description == "new"
    assert sorted(fruit.utterances) == ["apple", "mango"]
    rows = [u for u in index.get_utterances() if u.route == "fruit"]
    assert {u.metadata.get("sr_description") for u in rows} == {"new"}


def test_a_failed_delete_on_remove_leaves_the_router_aligned(make_index, mocker):
    index = make_index(HybridLocalIndex)
    router = build([ZEBRA, APPLE, MANGO], index)
    before = stored(index)
    mocker.patch.object(HybridLocalIndex, "delete", side_effect=RuntimeError("down"))

    with pytest.raises(RuntimeError, match="down"):
        router.remove(name="fruit")

    assert stored(index) == before
    # the sparse model still matches the rows the index holds
    assert router("zebra").name == "existing"
    assert router("apple").name == "new"
    assert router("mango").name == "fruit"


def test_retrying_a_remove_whose_write_failed_repairs_the_index(
    index_cls, make_index, mocker
):
    index = make_index(index_cls)
    router = build([ZEBRA, APPLE], index)
    add = mocker.patch.object(index_cls, "add", side_effect=RuntimeError("down"))

    with pytest.raises(RuntimeError, match="down"):
        router.remove(name="new")
    # the delete landed, so a retry finds the route gone but still rewrites the rest
    assert [u.route for u in index.get_utterances()] == ["existing"]
    add.side_effect = None
    add.reset_mock()
    mocker.stopall()
    rewrite = mocker.spy(index_cls, "add")
    router.remove(name="new")

    assert rewrite.call_count == 1
    assert [u.route for u in index.get_utterances()] == ["existing"]
    fresh = build([], reopen(index, make_index))
    assert [r.name for r in fresh.routes] == ["existing"]
    if routes_sparse(fresh):
        assert fresh("zebra").name == "existing"
        assert router("zebra").name == "existing"


@pytest.mark.parametrize("recovery", ["retry", "reopen"])
def test_recovering_from_a_partial_add_repairs_the_index(
    index_cls, make_index, mocker, recovery
):
    index = make_index(index_cls)
    router = build([ZEBRA], index)
    real_add = index_cls.add

    def partial(self, **records):
        # the new route's row lands, then the backend goes down before the rest
        keep = [i for i, r in enumerate(records["routes"]) if r == "new"]
        real_add(self, **{k: [v[i] for i in keep] for k, v in records.items()})
        raise RuntimeError("down")

    mocker.patch.object(index_cls, "add", partial)

    with pytest.raises(RuntimeError, match="down"):
        router.add(routes=APPLE)
    assert {u.route for u in index.get_utterances()} == {"existing", "new"}
    mocker.stopall()
    rewrite = mocker.spy(index_cls, "add")
    delete = mocker.spy(index_cls, "delete")
    if recovery == "retry":
        router.add(routes=APPLE)
    else:
        router = build([], reopen(index, make_index))

    # every row is written again, not only the new route's
    assert rewrite.call_count == 1
    assert sorted(rewrite.call_args.kwargs["routes"]) == ["existing", "new"]
    assert delete.call_count == 0
    fresh = build([], reopen(index, make_index))
    assert {r.name for r in fresh.routes} == {"existing", "new"}
    if routes_sparse(fresh):
        assert fresh("zebra").name == "existing"
        assert fresh("apple").name == "new"


def unfingerprinted(mocker):
    """rows as an index written before fit fingerprints existed holds them"""
    import semantic_router.routers.indexed as indexed

    plain = indexed._record_metadata
    mocker.patch.object(
        indexed, "_record_metadata", lambda route, sparse_fit=None: plain(route)
    )


def test_reopening_an_index_written_before_fingerprints_makes_no_writes(
    index_cls, make_index, mocker
):
    index = make_index(index_cls)
    unfingerprinted(mocker)
    build([ZEBRA, APPLE], index)
    mocker.stopall()
    add = mocker.spy(index_cls, "add")

    router = build([ZEBRA], reopen(index, make_index))

    assert add.call_count == 0
    assert {r.name for r in router.routes} == {"existing", "new"}


def test_growing_an_index_written_before_fingerprints_stamps_every_row(
    index_cls, make_index, mocker
):
    index = make_index(index_cls)
    unfingerprinted(mocker)
    build([ZEBRA], index)
    mocker.stopall()

    build([APPLE], reopen(index, make_index))
    add = mocker.spy(index_cls, "add")
    router = build([], reopen(index, make_index))

    marks = {u.metadata.get("sr_sparse_fit") for u in index.get_utterances()}
    assert len(marks) == 1 and None not in marks
    assert add.call_count == 0
    if routes_sparse(router):
        assert router("zebra").name == "existing"
        assert router("apple").name == "new"


def test_a_metadata_change_on_an_index_written_before_fingerprints_stamps_every_row(
    index_cls, make_index, mocker
):
    index = make_index(index_cls)
    unfingerprinted(mocker)
    build([ZEBRA, APPLE], index)
    mocker.stopall()

    described = Route(name="new", utterances=["apple"], description="fruit")
    build([described], reopen(index, make_index))
    add = mocker.spy(index_cls, "add")
    build([], reopen(index, make_index))

    marks = {u.metadata.get("sr_sparse_fit") for u in index.get_utterances()}
    assert len(marks) == 1 and None not in marks
    assert add.call_count == 0


@pytest.mark.parametrize("fails", ["add", "delete"])
def test_a_failed_remove_on_an_index_written_before_fingerprints_is_repaired_on_reopen(
    index_cls, make_index, mocker, fails
):
    index = make_index(index_cls)
    unfingerprinted(mocker)
    router = build([ZEBRA, APPLE, MANGO], index)
    mocker.stopall()
    if fails == "add":
        # the delete lands and not one surviving row is rewritten
        real = index_cls.add
        calls = []

        def add(self, *args, **kwargs):
            calls.append(kwargs["routes"])
            if len(calls) > 1:
                raise RuntimeError("down")
            return real(self, *args, **kwargs)

        mocker.patch.object(index_cls, "add", add)
    else:
        mocker.patch.object(index_cls, "delete", side_effect=RuntimeError("down"))

    with pytest.raises(RuntimeError, match="down"):
        router.remove(name="fruit")
    mocker.stopall()

    fresh = build([], reopen(index, make_index))
    names = {"existing", "new"} | ({"fruit"} if fails == "delete" else set())
    assert {r.name for r in fresh.routes} == names
    marks = {u.metadata.get("sr_sparse_fit") for u in index.get_utterances()}
    assert len(marks) == 1 and None not in marks
    if routes_sparse(fresh):
        assert fresh("zebra").name == "existing"
        assert fresh("apple").name == "new"


def test_retrying_a_remove_whose_marking_failed_part_way_still_marks_first(
    make_index, mocker
):
    index = make_index(HybridLocalIndex)
    unfingerprinted(mocker)
    router = build([ZEBRA, APPLE, MANGO], index)
    mocker.stopall()
    real = HybridLocalIndex.add

    def mark_only_fruit(self, **kwargs):
        keep = [i for i, r in enumerate(kwargs["routes"]) if r == "fruit"]
        part = {
            k: [v[i] for i in keep] if isinstance(v, list) else v
            for k, v in kwargs.items()
        }
        real(self, **part)
        raise RuntimeError("down")

    mocker.patch.object(HybridLocalIndex, "add", mark_only_fruit)
    with pytest.raises(RuntimeError, match="down"):
        router.remove(name="fruit")
    mocker.stopall()
    # the retry deletes the route, then fails before rewriting any survivor
    real_add = HybridLocalIndex.add

    def fail_after_marking(self, *args, **kwargs):
        if "fruit" not in kwargs["routes"]:
            raise RuntimeError("down")
        return real_add(self, *args, **kwargs)

    mocker.patch.object(HybridLocalIndex, "add", fail_after_marking)
    with pytest.raises(RuntimeError, match="down"):
        router.remove(name="fruit")
    mocker.stopall()

    fresh = build([], index)
    assert {r.name for r in fresh.routes} == {"existing", "new"}
    assert fresh("zebra").name == "existing"
    assert fresh("apple").name == "new"


def ascii_punctuation_only(mocker):
    """TF-IDF as releases up to 1.4.1 fitted it: other punctuation stays on the word"""
    mocker.patch.object(
        TfidfEncoder,
        "_preprocess",
        lambda self, doc: doc.lower().translate(
            str.maketrans("", "", string.punctuation)
        ),
    )
    mocker.patch.object(TfidfEncoder, "_fit_version", lambda self, texts: None)


BOOKS = Route(name="books", utterances=["a “novel”", "the novel"])
CHAT = Route(name="chat", utterances=["hello zebra", "quiet…"])


@pytest.mark.parametrize("marked", [True, False], ids=["marked", "unmarked"])
def test_an_index_with_unicode_punctuation_from_an_older_release_is_encoded_once(
    index_cls, make_index, mocker, marked
):
    index = make_index(index_cls)
    ascii_punctuation_only(mocker)
    if not marked:
        unfingerprinted(mocker)
    build([BOOKS, CHAT], index)
    mocker.stopall()
    add = mocker.spy(index_cls, "add")

    router = build([], reopen(index, make_index))

    # the word ids moved: every row is written again, once
    assert add.call_count == 1
    assert sorted(add.call_args.kwargs["routes"]) == ["books", "books", "chat", "chat"]
    if routes_sparse(router):
        for query, name in [("novel", "books"), ("zebra", "chat"), ("quiet", "chat")]:
            scores = asyncio.run(router._scores(query))
            assert max(scores, key=lambda n: scores[n]) == name
    build([], reopen(index, make_index))
    assert add.call_count == 1


def test_an_index_with_ascii_punctuation_from_an_older_release_is_not_rewritten(
    index_cls, make_index, mocker
):
    index = make_index(index_cls)
    ascii_punctuation_only(mocker)
    build([Route(name="existing", utterances=["zebra, (ok)?"]), APPLE], index)
    mocker.stopall()
    add = mocker.spy(index_cls, "add")

    build([], reopen(index, make_index))

    assert add.call_count == 0


class WordTokenizer(BaseTokenizer):
    """numbers its words in the order given"""

    def __init__(self, *words: str) -> None:
        super().__init__()
        self._ids = {word: i for i, word in enumerate(words, start=1)}

    @property
    def vocab_size(self) -> int:
        return len(self._ids) + 1

    def tokenize(self, texts, pad: bool = True) -> np.ndarray:
        rows = [[self._ids[w] for w in t.split() if w in self._ids] for t in texts]
        width = max(len(row) for row in rows)
        return np.array([row + [0] * (width - len(row)) for row in rows])


ANIMALS = Route(name="animals", utterances=["zebra", "zebra crossing the river"])
FRUITS = Route(name="fruits", utterances=["apple", "apple on the table"])
WORDS = ["zebra", "crossing", "the", "river", "apple", "on", "table"]


def bm25_router(index, routes=(ANIMALS, FRUITS), **settings) -> IndexedRouter:
    settings.setdefault("tokenizer", WordTokenizer(*WORDS))
    return IndexedRouter(
        encoder=ConstantEncoder(),
        routes=list(routes),
        index=index,
        sparse_encoder=BM25Encoder(**settings),
        alpha=0.0,
    )


def sparse_rows(index: HybridLocalIndex) -> dict:
    assert index.sparse_index is not None
    texts = [str(u.utterance) for u in index.get_utterances()]
    return dict(zip(texts, index.sparse_index))


@pytest.mark.parametrize(
    "settings",
    [{"k1": 0.9}, {"b": 0.0}, {"tokenizer": WordTokenizer(*reversed(WORDS))}],
    ids=["k1", "b", "tokenizer"],
)
@pytest.mark.parametrize("routes", [(ANIMALS, FRUITS), ()], ids=["same", "none"])
def test_reopening_with_other_bm25_settings_encodes_the_rows_once(
    make_index, mocker, settings, routes
):
    index = make_index(HybridLocalIndex)
    bm25_router(index)
    fresh = make_index(HybridLocalIndex)
    bm25_router(fresh, **settings)
    add = mocker.spy(HybridLocalIndex, "add")

    router = bm25_router(index, routes, **settings)

    assert add.call_count == 1
    assert sparse_rows(index) == sparse_rows(fresh)
    assert router("zebra").name == "animals"
    assert router("apple").name == "fruits"
    bm25_router(index, routes, **settings)
    assert add.call_count == 1


def test_a_default_bm25_index_from_an_older_release_is_not_rewritten(
    make_index, mocker
):
    index = make_index(HybridLocalIndex)
    # the mark releases up to 1.5.0 wrote, whatever the settings
    mocker.patch.object(BM25Encoder, "_fit_version", lambda self, texts: None)
    bm25_router(index, tokenizer=None)
    mocker.stopall()
    add = mocker.spy(HybridLocalIndex, "add")

    bm25_router(index, tokenizer=None)

    assert add.call_count == 0
