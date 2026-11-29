"""IndexedRouter end to end on every index backend, with a real local encoder
(all-MiniLM-L6-v2 through fastembed, downloaded once and cached; no API keys).

The index is the router's single source of truth: ``router.routes`` reads it, so two
routers on one index always agree on what routes exist.
"""

import asyncio

import pytest

from semantic_router.encoders import FastEmbedEncoder, TfidfEncoder
from semantic_router.index import (
    BaseIndex,
    HybridLocalIndex,
    LocalIndex,
    MongoDbIndex,
    PineconeIndex,
    PostgresIndex,
    QdrantIndex,
)
from semantic_router.route import Route
from semantic_router.routers import IndexedRouter
from semantic_router.schema import RouteChoice

pytest.importorskip("fastembed")


class LocalTestEncoder(FastEmbedEncoder):
    name: str = "sentence-transformers/all-MiniLM-L6-v2"


POLITICS = Route(
    name="politics",
    utterances=[
        "isn't politics the best thing ever",
        "why don't you tell me about your political opinions",
        "don't you just love the president",
        "they're going to destroy this country!",
        "they will save the country!",
    ],
    description="Opinions about politics and politicians.",
    metadata={"team": "trust-and-safety"},
)
CHITCHAT = Route(
    name="chitchat",
    utterances=[
        "how's the weather today?",
        "how are things going?",
        "lovely weather today",
        "the weather is horrendous",
        "let's go to the chippy",
    ],
)
BILLING = Route(
    name="billing",
    utterances=[
        "I was charged twice for my order",
        "can I get a refund please",
        "my card payment failed",
    ],
    confidence_threshold=0.2,
)
ROUTES = [POLITICS, CHITCHAT]
N_UTTERANCES = sum(len(r.utterances) for r in ROUTES)


@pytest.fixture(scope="module")
def encoder() -> LocalTestEncoder:
    return LocalTestEncoder()


@pytest.fixture(
    params=[
        LocalIndex,
        HybridLocalIndex,
        PineconeIndex,
        PostgresIndex,
        QdrantIndex,
        MongoDbIndex,
    ],
    ids=lambda cls: cls.__name__,
)
def index_cls(request):
    return request.param


@pytest.fixture
def index(index_cls, make_index) -> BaseIndex:
    return make_index(index_cls)


def make_router(index: BaseIndex, encoder, routes=ROUTES, **kwargs) -> IndexedRouter:
    if isinstance(index, HybridLocalIndex):
        # a fitted sparse encoder exercises the refit-and-rebuild path on add
        kwargs.setdefault("sparse_encoder", TfidfEncoder())
    return IndexedRouter(encoder=encoder, routes=routes, index=index, **kwargs)


def second_handle(index: BaseIndex, make_index) -> BaseIndex:
    """Another index object on the same stored index, as a second process would open
    it. The in-memory indexes can only be shared as the same object."""
    if isinstance(index, (PineconeIndex, PostgresIndex, QdrantIndex, MongoDbIndex)):
        return make_index(type(index), name=index.index_name)
    return index


def as_dicts(routes: list[Route]) -> dict:
    return {
        r.name: {
            "utterances": sorted(map(str, r.utterances)),
            "description": r.description,
            "confidence_threshold": r.confidence_threshold,
            "metadata": r.metadata,
        }
        for r in routes
    }


def test_routes_read_back_from_the_index(index, encoder):
    router = make_router(index, encoder)

    assert as_dicts(router.routes) == as_dicts(ROUTES)
    assert len(index.get_utterances()) == N_UTTERANCES


def test_classifies_queries(index, encoder):
    router = make_router(index, encoder)

    assert router("don't you love politics?").name == "politics"
    assert router("how's the weather today?").name == "chitchat"


@pytest.mark.asyncio
async def test_acall_classifies_queries(index, encoder):
    router = make_router(index, encoder)

    choice = await router.acall("don't you love politics?")

    assert isinstance(choice, RouteChoice)
    assert choice.name == "politics"


@pytest.mark.asyncio
async def test_returns_matched_utterances_when_requested(index, encoder):
    router = make_router(index, encoder, top_k=1)
    politics = POLITICS.utterances[0]
    chitchat = CHITCHAT.utterances[0]

    default_choice = router(politics)
    assert default_choice.name == "politics"
    assert default_choice.matched_utterances is None

    sync_choice = router(politics, return_utterances=True)
    async_politics, async_chitchat = await asyncio.gather(
        router.acall(politics, return_utterances=True),
        router.acall(chitchat, return_utterances=True),
    )

    for choice, route, text in (
        (sync_choice, "politics", politics),
        (async_politics, "politics", politics),
        (async_chitchat, "chitchat", chitchat),
    ):
        assert choice.name == route
        assert choice.matched_utterances is not None
        (match,) = choice.matched_utterances
        assert (match.route, match.text) == (route, text)
        assert match.score == pytest.approx(1.0, abs=1e-4)


def test_limit_none_ranks_every_route(index, encoder):
    router = make_router(index, encoder)

    choices = router("don't you love politics?", limit=None)

    assert [c.name for c in choices] == ["politics", "chitchat"]
    assert choices[0].confidence >= choices[1].confidence


def test_add_route(index, encoder):
    router = make_router(index, encoder)
    router.add(routes=BILLING)

    assert {r.name for r in router.routes} == {"politics", "chitchat", "billing"}
    assert router("I'd like my money back").name == "billing"


def test_remove_route(index, encoder):
    router = make_router(index, encoder)
    router.remove(name="politics")

    assert [r.name for r in router.routes] == ["chitchat"]
    assert {u.route for u in index.get_utterances()} == {"chitchat"}
    assert router("don't you love politics?").name == "chitchat"


def test_remove_a_route_that_is_not_there(index, encoder):
    router = make_router(index, encoder)
    router.remove(name="not-a-route")

    assert as_dicts(router.routes) == as_dicts(ROUTES)


def test_route_threshold_is_read_from_the_index(index, encoder):
    strict = POLITICS.model_copy(update={"confidence_threshold": 0.99})
    router = make_router(index, encoder, routes=[strict, CHITCHAT])

    # politics is the top route but can't clear its own 0.99 bar on a paraphrase
    assert router("don't you love politics?").name != "politics"
    stored = {r.name: r for r in router.routes}
    assert stored["politics"].confidence_threshold == 0.99


def test_router_threshold_applies_when_the_route_has_none(index, encoder):
    router = make_router(index, encoder, confidence_threshold=0.99)

    assert router("don't you love politics?") == RouteChoice()


def test_constructing_twice_on_one_index_does_not_duplicate(index, encoder, make_index):
    first = make_router(index, encoder)
    sparse = {"sparse_encoder": first.sparse_encoder} if first.sparse_encoder else {}
    make_router(second_handle(index, make_index), encoder, **sparse)

    assert len(index.get_utterances()) == N_UTTERANCES


def test_a_router_on_a_filled_index_needs_no_routes(index, encoder, make_index):
    first = make_router(index, encoder)
    sparse = {"sparse_encoder": first.sparse_encoder} if first.sparse_encoder else {}

    second = make_router(second_handle(index, make_index), encoder, routes=(), **sparse)

    assert as_dicts(second.routes) == as_dicts(ROUTES)
    assert second("don't you love politics?").name == "politics"


def writer_and_reader(index, encoder, make_index, **kwargs):
    """two routers on one index, as two processes would share it"""
    writer = make_router(index, encoder)
    sparse = {"sparse_encoder": writer.sparse_encoder} if writer.sparse_encoder else {}
    reader = make_router(second_handle(index, make_index), encoder, **sparse, **kwargs)
    return writer, reader


def test_another_routers_route_shows_up_after_refresh(index, encoder, make_index):
    writer, reader = writer_and_reader(index, encoder, make_index)
    writer.add(routes=BILLING)

    # the reader's routes are a cache of the index, filled when it last read it
    assert "billing" not in {r.name for r in reader.routes}
    reader.refresh()
    billing = {r.name: r for r in reader.routes}["billing"]
    assert billing.confidence_threshold == 0.2


@pytest.mark.asyncio
async def test_arefresh_reads_the_index_again(index, encoder, make_index):
    writer, reader = writer_and_reader(index, encoder, make_index)
    writer.add(routes=BILLING)

    await reader.arefresh()

    assert "billing" in {r.name for r in reader.routes}


def test_refresh_interval_zero_rereads_on_every_call(index, encoder, make_index):
    writer, reader = writer_and_reader(index, encoder, make_index, refresh_interval=0)
    writer.add(routes=BILLING)

    assert reader("I'd like my money back").name == "billing"
    assert "billing" in {r.name for r in reader.routes}


def test_a_query_finds_a_route_that_is_not_cached_yet(index, encoder, make_index):
    writer, reader = writer_and_reader(index, encoder, make_index)
    writer.add(routes=BILLING)

    # the search runs against the index, so the new route comes back before a refresh;
    # the cache only supplies the route list and each route's settings
    assert reader("I'd like my money back").name == "billing"
    assert "billing" not in {r.name for r in reader.routes}


@pytest.mark.parametrize("refresh_interval", [None, 3600.0])
@pytest.mark.asyncio
async def test_a_call_reads_no_routes_while_the_cache_is_fresh(
    index, encoder, mocker, refresh_interval
):
    router = make_router(index, encoder, refresh_interval=refresh_interval)
    reads = [
        mocker.spy(BaseIndex, "get_routes"),
        mocker.spy(BaseIndex, "aget_routes"),
    ]

    router("don't you love politics?")
    await router.acall("how's the weather today?")
    router("tell me about the election", limit=None)

    assert [spy.call_count for spy in reads] == [0, 0]


def test_fit_and_evaluate(index, encoder):
    router = make_router(index, encoder)
    X = [
        "what do you think about the government",
        "who should I vote for in the election",
        "what's the weather going to be like",
        "how has your day been",
        "what is the weather like on mars",  # no route should match
    ]
    y = ["politics", "politics", "chitchat", "chitchat", None]

    report = router.fit(X=X, y=y)

    assert report.n == 5
    assert report.accuracy == 1.0  # over the queries that have a route
    assert router.calibrated
    # no threshold is set, so some route always wins and the None query is a miss
    assert router.evaluate(X=X, y=y) == 0.8
