import asyncio

import numpy as np
import pytest

from semantic_router.route import Route
from semantic_router.routers import Chain, Merge
from semantic_router.routers.base import BaseRouter

ROUTES = [Route(name="a", utterances=["a"]), Route(name="b", utterances=["b"])]


class Canned(BaseRouter):
    def __init__(self, scores, probabilistic=False, **kw):
        super().__init__(ROUTES, **kw)
        self.canned, self.probabilistic, self.calls = scores, probabilistic, 0

    async def _scores(self, query):
        self.calls += 1
        return dict(self.canned)


def test_chain_falls_through_when_first_is_unsure():
    unsure = Canned({"a": 0.5, "b": 0.4}, confidence_threshold=0.8)
    sure = Canned({"a": 0.1, "b": 0.9}, probabilistic=True)
    pick = Chain(routers=[unsure, sure])("q")
    assert pick.name == "b" and unsure.calls == 1 and sure.calls == 1


def test_chain_stops_at_first_confident_router():
    first = Canned({"a": 0.95, "b": 0.05}, confidence_threshold=0.8)
    second = Canned({"a": 0.0, "b": 1.0})
    assert Chain(routers=[first, second])("q").name == "a" and second.calls == 0


def test_chain_falls_through_an_empty_router():
    empty = Canned({})
    fallback = Canned({"b": 0.9})
    choice = Chain(routers=[empty, fallback])("q")
    assert choice.name == "b" and choice.confidence == 0.9
    assert empty.calls == fallback.calls == 1


@pytest.mark.parametrize("limit", [1, None])
def test_chain_empty_final_scores_return_no_route(limit):
    unsure = Canned({"a": 0.1}, confidence_threshold=0.8)
    chain = Chain(routers=[unsure, Canned({})])
    choice = asyncio.run(chain.acall("q", limit=limit))
    if limit == 1:
        assert choice.name is None and choice.confidence is None
    else:
        assert choice == []


def test_chain_all_empty_scores_return_no_route():
    chain = Chain(routers=[Canned({}), Canned({})])
    assert chain("q").name is None


def test_chain_is_calibrated_only_when_every_link_is():
    mixed = [Canned({"a": 1}), Canned({"a": 1}, probabilistic=True)]
    assert not Chain(routers=mixed).calibrated
    both = [Canned({"a": 1}, probabilistic=True), Canned({"a": 1}, probabilistic=True)]
    assert Chain(routers=both).calibrated


def test_merge_takes_a_weighted_mean():
    m = Merge(
        routers=[Canned({"a": 1.0, "b": 0.0}), Canned({"a": 0.0, "b": 1.0})],
        weights=[3, 1],
    )
    picks = m("q", limit=None)
    assert {p.name: round(p.confidence, 2) for p in picks} == {"a": 0.75, "b": 0.25}


@pytest.mark.parametrize("weights", [[1], [1, 1, 1], []])
def test_merge_wants_one_weight_per_router(weights):
    with pytest.raises(ValueError, match=f"{len(weights)} weights for 2 routers"):
        Merge(routers=[Canned({"a": 1.0}), Canned({"a": 0.0})], weights=weights)


@pytest.mark.parametrize(
    "weights",
    [[0, 0], [-1, 2], [1, float("nan")], [float("inf"), 1], [1, float("-inf")]],
)
def test_merge_wants_weights_that_add_up(weights):
    with pytest.raises(ValueError, match="weights must be finite"):
        Merge(routers=[Canned({"a": 1.0}), Canned({"a": 0.0})], weights=weights)


def test_merge_takes_huge_weights_without_overflow():
    m = Merge(
        routers=[Canned({"a": 0.75}), Canned({"a": 0.75})], weights=[1e308, 1e308]
    )
    assert m("q").confidence == pytest.approx(0.75)


def test_merge_reads_the_weights_at_each_call():
    routers = [Canned({"a": 1.0}), Canned({"a": 0.0})]
    m = Merge(routers=routers, weights=[1, 1])
    assert m("q").confidence == pytest.approx(0.5)
    m.weights[0] = 3
    assert m("q").confidence == pytest.approx(0.75)
    m.weights[0] = float("inf")
    with pytest.raises(ValueError, match="weights must be finite"):
        m("q")
    assert [r.calls for r in routers] == [2, 2]  # no router ran for the bad call


def test_chain_checks_the_top_routes_own_bar():
    strict = [Route(name="a", utterances=["a"], confidence_threshold=0.99), ROUTES[1]]

    class Strict(Canned):
        def __init__(self, scores, **kw):
            super().__init__(scores, **kw)
            self.routes = list(strict)

    first = Strict({"a": 0.9, "b": 0.1}, confidence_threshold=0.5)
    second = Canned({"a": 0.0, "b": 1.0})
    # 0.9 clears the router's 0.5 but not route a's own 0.99, so the chain falls through
    assert Chain(routers=[first, second])("q").name == "b" and second.calls == 1


def test_chain_and_merge_read_their_routes_live():
    first = Canned({"a": 1.0, "b": 0.0})
    chain, merge = Chain(routers=[first]), Merge(routers=[first])
    first.routes = [*first.routes, Route(name="c", utterances=["c"])]
    assert [r.name for r in chain.routes] == ["a", "b", "c"]
    assert [r.name for r in merge.routes] == ["a", "b", "c"]


def test_a_flat_calibrator_never_reorders_routes():
    from semantic_router.calibration import Calibrator

    flat = Calibrator("platt", {"a": [0.0], "b": [0.0]})  # every score maps to 0.5
    r = Canned({"a": 0.2, "b": 0.9}, calibrator=flat)
    assert r("q").name == "b"
    assert Chain(routers=[r])("q").name == "b"


def test_an_empty_pick_on_a_calibrated_router_says_calibrated():
    r = Canned({"a": 0.2, "b": 0.1}, probabilistic=True, confidence_threshold=0.9)
    choice = r("q")
    assert choice.name is None and choice.calibrated


class Batched(BaseRouter):
    """scores from a table per query, and records the size of every batch it is asked"""

    def __init__(self, table, **kw):
        super().__init__(ROUTES, **kw)
        self.table, self.batches = table, []

    async def _scores(self, query):
        return dict(self.table[query])

    async def _scores_many(self, queries):
        self.batches.append(len(queries))
        return [dict(self.table[q]) for q in queries]


def test_chain_batches_and_only_passes_on_the_unsure_queries():
    sure, unsure = {"a": 0.9, "b": 0.1}, {"a": 0.5, "b": 0.4}
    first = Batched({"q1": sure, "q2": unsure, "q3": sure}, confidence_threshold=0.8)
    second = Batched({q: {"a": 0.0, "b": 1.0} for q in ("q1", "q2", "q3")})
    chain = Chain(routers=[first, second])
    scored = asyncio.run(chain._scores_many(["q1", "q2", "q3"]))
    assert first.batches == [3] and second.batches == [1]  # one batch each
    assert [max(s, key=s.get) for s in scored] == ["a", "b", "a"]  # order kept
    assert chain("q2").name == "b"  # a single query takes the same path


def test_merge_scores_the_whole_batch_once_per_router():
    one = Batched({"q1": {"a": 1.0, "b": 0.0}, "q2": {"a": 0.0, "b": 1.0}})
    two = Batched({"q1": {"a": 1.0, "b": 0.0}, "q2": {"a": 0.0, "b": 1.0}})
    merge = Merge(routers=[one, two])
    scored = asyncio.run(merge._scores_many(["q1", "q2"]))
    assert one.batches == [2] and two.batches == [2]
    assert [max(s, key=s.get) for s in scored] == ["a", "b"]


def test_chain_preserves_batch_order_with_empty_results():
    first = Batched(
        {"early": {"a": 0.9}, "fallback": {}, "missing": {}},
        confidence_threshold=0.8,
    )
    second = Batched({"fallback": {"b": 0.9}, "missing": {}})
    chain = Chain(routers=[first, second])
    queries = ["missing", "early", "fallback"]
    assert asyncio.run(chain._scores_many(queries)) == [{}, {"a": 0.9}, {"b": 0.9}]
    assert first.batches == [3] and second.batches == [2]
    assert chain.evaluate(queries, [None, "a", "b"]) == 1.0


class Barred(Canned):
    """canned scores, with a threshold on every route"""

    def __init__(self, scores, bar, **kw):
        super().__init__(scores, **kw)
        self.routes = [Route(name=n, confidence_threshold=bar) for n in scores]


@pytest.mark.parametrize("utterances", [False, True])
@pytest.mark.parametrize(
    "last, chain_bar, name",
    [
        # below the chain's bar, but over the bar of the router that answered
        (Barred({"b": 0.5}, bar=0.2), 0.7, "b"),
        (Canned({"b": 0.5}, confidence_threshold=0.2), 0.7, "b"),
        # over the chain's bar, but below the bar of the router that answered
        (Barred({"b": 0.3}, bar=0.8), 0.2, None),
        (Canned({"b": 0.3}, confidence_threshold=0.8), None, None),
        # that router has no bar: the chain's decides
        (Canned({"b": 0.5}), 0.7, None),
        (Canned({"b": 0.5}), 0.4, "b"),
    ],
)
def test_the_bar_of_the_router_that_answers_a_chain_decides(
    last, chain_bar, name, utterances
):
    # the first router has a bar for "b" too, which must not be used
    first = Barred({"a": 0.1, "b": 0.0}, bar=0.6)
    chain = Chain(routers=[first, last], confidence_threshold=chain_bar)

    assert chain("q", return_utterances=utterances).name == name
    assert chain.evaluate(X=["q"], y=[name]) == 1.0
    # nested, the outer chain and its bar don't change the answer
    for outer in (
        Chain(routers=[chain], confidence_threshold=0.45),
        Chain(routers=[Canned({}), chain]),
    ):
        assert outer("q", return_utterances=utterances).name == name


def test_a_per_call_threshold_still_wins_over_every_bar_in_a_chain():
    chain = Chain(routers=[Barred({"b": 0.5}, bar=0.8)])
    assert chain("q").name is None
    assert chain("q", threshold=0.4).name == "b"
    assert chain("q", threshold=0.6).name is None


def test_a_fitted_chain_judges_a_routers_bar_on_that_routers_confidence():
    chain = Chain(routers=[Barred({"b": 0.5}, bar=0.4)])
    chain.calibrator = lambda raw: raw / 10

    choice = chain("q")

    assert choice.name == "b" and choice.confidence == 0.05


def test_merge_uses_the_highest_threshold_set_on_a_route():
    low, high = Barred({"d": 0.8}, bar=0.3), Barred({"d": 0.8}, bar=0.9)
    for routers in ([low, high], [high, low], [Canned({"d": 0.8}), high]):
        assert Merge(routers=routers, confidence_threshold=0.1)("q").name is None
    assert Merge(routers=[low, low], confidence_threshold=0.9)("q").name == "d"
    # inside another composition too
    nested = Merge(routers=[low, Chain(routers=[low, high])])
    assert nested("q").name is None


def test_merge_uses_its_own_threshold_for_routes_without_one():
    strict = Canned({"a": 0.8}, confidence_threshold=0.95)
    assert Merge(routers=[strict, strict])("q").name == "a"
    assert Merge(routers=[strict, strict], confidence_threshold=0.9)("q").name is None


@pytest.mark.parametrize("utterances", [False, True])
def test_a_calibrated_chain_asks_the_next_router_when_its_own_bar_is_missed(utterances):
    first, second = Canned({"a": 0.8}), Canned({"b": 0.96})
    chain = Chain(routers=[first, second], confidence_threshold=0.7)
    # 0.8 clears the bar, the 0.6 it is calibrated to doesn't
    chain.calibrator = lambda raw: raw * 0.75

    choice = chain("q", return_utterances=utterances)

    assert choice.name == "b" and choice.confidence == pytest.approx(0.72)
    assert chain.evaluate(X=["q"], y=["b"]) == 1.0


@pytest.mark.parametrize("score, calls", [(0.8, 0), (0.6, 1)])
def test_a_calibrator_that_raises_confidence_does_not_stop_a_chain_earlier(
    score, calls
):
    first, second = Canned({"a": score}), Canned({"b": 0.75})
    chain = Chain(routers=[first, second], confidence_threshold=0.7)
    chain.calibrator = lambda raw: raw * 1.25
    assert chain("q").name == ("b" if calls else "a") and second.calls == calls


class Lookup(BaseRouter):
    """scores route "a" by query"""

    def __init__(self, scores):
        super().__init__(ROUTES)
        self.lookup = scores

    async def _scores(self, query):
        return {"a": self.lookup[query]}


def fitted_chain():
    # the first router is sure of itself but often wrong, the second one is right
    X = [f"q{i}" for i in range(40)]
    y = ["a" if i % 2 else None for i in range(40)]
    first = Lookup({q: 0.6 + (i % 10) / 50 for i, q in enumerate(X)})
    second = Lookup({q: 0.95 if t else 0.05 for q, t in zip(X, y)})
    chain = Chain(routers=[first, second], confidence_threshold=0.7)
    chain.fit(X, y)
    return chain, X, y


def test_refitting_a_chain_does_not_depend_on_the_calibrator_it_replaces():
    chain, X, y = fitted_chain()
    raw = [0.1, 0.5, 0.7, 0.9]
    before = list(chain.calibrator(np.array(raw)))
    chain.fit(X, y)
    assert list(chain.calibrator(np.array(raw))) == before


def test_a_call_during_a_refit_still_uses_the_calibrator():
    chain, X, y = fitted_chain()
    chain.calibrator = lambda raw: raw * 0  # nothing clears the bar
    seen = []

    class Asks(Lookup):
        async def _scores(self, query):
            if not seen:
                seen.append(None)
                seen.append(await chain.acall(X[1]))
            return await super()._scores(query)

    chain.routers[0] = Asks(chain.routers[0].lookup)
    chain.fit(X, y)

    assert seen[1].name is None


def test_a_failed_fit_keeps_a_chains_calibrator():
    chain, X, y = fitted_chain()
    before = chain.calibrator
    chain.routers = [Canned({})]
    with pytest.raises(ValueError):
        chain.fit(X, y)
    assert chain.calibrator is before


@pytest.mark.parametrize("utterances", [False, True])
@pytest.mark.parametrize("bar, threshold, expected", [(0.5, 0.9, "b"), (0.9, 0.8, "a")])
def test_call_threshold_decides_when_a_chain_stops(
    utterances, bar, threshold, expected
):
    first = Barred({"a": 0.8}, bar=bar)
    second = Canned({"b": 0.95})
    chain = Chain(routers=[first, second], confidence_threshold=0.99)

    choice = chain("q", threshold=threshold, return_utterances=utterances)

    assert choice.name == expected
    assert second.calls == (1 if expected == "b" else 0)
    assert chain("q").name == ("a" if bar == 0.5 else None)


@pytest.mark.asyncio
async def test_call_threshold_checks_the_chains_calibrated_confidence():
    chain = Chain(routers=[Canned({"a": 0.8}), Canned({"b": 0.96})])
    chain.calibrator = lambda raw: raw * 0.75
    choice = await chain.acall("q", threshold=0.7)
    assert choice.name == "b" and choice.confidence == pytest.approx(0.72)


@pytest.mark.asyncio
async def test_concurrent_chain_calls_keep_their_own_thresholds():
    class Slow(Canned):
        async def _scores(self, query):
            await asyncio.sleep(0)
            return await super()._scores(query)

    chain = Chain(routers=[Slow({"a": 0.8}), Canned({"b": 0.95})])
    strict, relaxed = await asyncio.gather(
        chain.acall("q", threshold=0.9), chain.acall("q", threshold=0.0)
    )
    assert (strict.name, relaxed.name) == ("b", "a")


@pytest.mark.parametrize("utterances", [False, True])
@pytest.mark.parametrize("threshold, expected", [(0.9, "b"), (0.7, "a")])
def test_call_threshold_reaches_a_chain_inside_a_chain(utterances, threshold, expected):
    inner = Chain(routers=[Barred({"a": 0.8}, bar=0.5), Canned({"b": 0.95})])
    last = Canned({"c": 0.99})
    chain = Chain(routers=[Chain(routers=[inner]), last])

    choice = chain("q", threshold=threshold, return_utterances=utterances)

    assert choice.name == expected
    assert last.calls == 0
    assert inner._call_threshold is None


class Exact(BaseRouter):
    """scores 1.0 for a route that lists the query, else 0.0"""

    async def _scores(self, query):
        return {r.name: float(query in r.utterances) for r in self.routes}


@pytest.mark.parametrize("composite", [Chain, Merge])
def test_add_and_remove_reach_every_router(composite):
    routers = [Exact(ROUTES), Exact(ROUTES)]
    combined = composite(routers=routers, confidence_threshold=0.5)

    combined.add(Route(name="c", utterances=["c"]))
    assert [[r.name for r in x.routes] for x in routers] == [["a", "b", "c"]] * 2
    assert combined("c").name == "c"

    combined.remove("a")
    assert [[r.name for r in x.routes] for x in routers] == [["b", "c"]] * 2
    assert combined("a").name is None


def test_add_and_remove_reach_routers_nested_deeper():
    leaves = [Exact(ROUTES) for _ in range(3)]
    chain = Chain(routers=[leaves[0], Merge(routers=leaves[1:])])

    chain.add(Route(name="c", utterances=["c"]))
    chain.remove("a")

    assert [[r.name for r in x.routes] for x in leaves] == [["b", "c"]] * 3


def test_a_route_change_refits_a_composite_with_every_routers_labels(monkeypatch):
    # the routers hold different routes, so the first one's names aren't all of them
    chain = Chain(
        routers=[Exact([ROUTES[0]]), Exact([ROUTES[1]])], confidence_threshold=0.5
    )
    X, y = ["a", "b", "x", "y"], ["a", "b", None, None]
    chain.fit(X, y)
    afit, refitted = Chain.afit, []

    async def spy(self, X, y, method):
        refitted.append(y)
        return await afit(self, X, y, method)

    monkeypatch.setattr(Chain, "afit", spy)
    chain.add(Route(name="c", utterances=["c"]))

    assert refitted == [y]


class Down(Exact):
    """an Exact router whose route changes fail"""

    async def _on_add(self, routes):
        raise ConnectionError("down")

    async def _on_remove(self, name):
        raise ConnectionError("down")


def fitted(composite):
    combined = composite(
        routers=[Exact(ROUTES), Exact(ROUTES)], confidence_threshold=0.5
    )
    combined.fit(["a", "b", "x", "y"], ["a", "b", None, None])
    assert combined.calibrator is not None
    return combined


@pytest.mark.parametrize("composite", [Chain, Merge])
@pytest.mark.parametrize(
    "method, arg, changed",
    [
        ("add", Route(name="c", utterances=["c"]), ["a", "b", "c"]),
        ("remove", "a", ["b"]),
    ],
)
def test_a_failed_route_change_drops_the_composites_calibrator(
    composite, method, arg, changed
):
    combined = fitted(composite)
    combined.routers[1] = Down(ROUTES)

    with pytest.raises(ConnectionError):
        getattr(combined, method)(arg)

    assert combined.calibrator is None
    # the router before the one that failed keeps its change
    assert [r.name for r in combined.routers[0].routes] == changed


@pytest.mark.parametrize("composite", [Chain, Merge])
@pytest.mark.parametrize(
    "method, arg", [("add", Route(name="c", utterances=["c"])), ("remove", "a")]
)
def test_a_failed_route_change_drops_that_routers_calibrator(composite, method, arg):
    combined = fitted(composite)
    failing = Down(ROUTES)
    failing.fit(["a", "b", "x", "y"], ["a", "b", None, None])
    combined.routers[1] = failing

    with pytest.raises(ConnectionError):
        getattr(combined, method)(arg)

    assert failing.calibrator is None


@pytest.mark.parametrize("composite", [Chain, Merge])
def test_a_failed_refit_after_a_route_change_drops_the_calibrator(composite):
    combined = fitted(composite)

    async def down(query):
        raise ConnectionError("down")

    combined.routers[1]._scores = down
    with pytest.raises(ConnectionError):
        combined.add(Route(name="c", utterances=["c"]))

    assert combined.calibrator is None
