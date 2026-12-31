"""compose routers: fall through a chain, or merge several opinions into one."""

from __future__ import annotations

import asyncio
import copy
import math
from typing import Awaitable, Callable, Sequence

from semantic_router.calibration import Method
from semantic_router.route import Route
from semantic_router.routers.base import (
    BaseRouter,
    FitReport,
    JudgedScores,
    QueryResult,
)
from semantic_router.schema import MatchedUtterance, RouteChoice
from semantic_router.utils.logger import logger


class _Composite(BaseRouter):
    """a router made of routers. it holds no routes of its own, so `add` and `remove`
    go to every router inside."""

    routers: list[BaseRouter]

    async def aadd(self, routes: Route | Sequence[Route]) -> None:
        new = [routes] if isinstance(routes, Route) else list(routes)
        await self._change_each(lambda r: r.aadd(new))

    async def aremove(self, name: str) -> None:
        await self._change_each(lambda r: r.aremove(name))

    async def _change_each(
        self, change: Callable[[BaseRouter], Awaitable[None]]
    ) -> None:
        try:
            for r in self.routers:
                try:
                    await change(r)
                except BaseException:
                    # it may have changed its routes before raising, and it never refitted
                    _drop_calibrator(r)
                    raise
            await self._refit()
        except BaseException:
            # routes may have changed by now, so the calibrator no longer describes them
            _drop_calibrator(self)
            raise

    def _route_names(self) -> set[str]:
        return {name for r in self.routers for name in r._route_names()}


class Chain(_Composite):
    """try routers in order; the first whose best confidence clears its bar answers.

    The bars of the router that answered decide which routes are returned. The chain's own
    `confidence_threshold` is for routes that router has no threshold for. Once the chain
    is fitted, a confidence has to clear it before and after the chain's calibration to
    stop there, and after it to be returned.

    Matched utterances, when asked for, are those of the router that answered.
    """

    def __init__(
        self,
        routers: Sequence[BaseRouter],
        confidence_threshold: float | None = None,
    ):
        self.routers = list(routers)
        super().__init__([], confidence_threshold)

    @property
    def routes(self) -> list[Route]:
        # the first router's routes, read live, so later index changes show through
        return self.routers[0].routes

    @routes.setter
    def routes(self, value: list[Route]) -> None:
        pass  # a chain holds no routes of its own

    def _bar(self, name: str) -> float | None:
        # `routes` is the first router's, which may not be the one that answers
        return self.confidence_threshold

    @property
    def calibrated(self) -> bool:
        return all(r.calibrated for r in self.routers)

    _call_threshold: float | None = None

    async def acall(
        self,
        query: str,
        limit: int | None = 1,
        threshold: float | None = None,
        return_utterances: bool = False,
    ) -> RouteChoice | list[RouteChoice]:
        # Keep the override local to this call, including concurrent calls through
        # the same chain. Both scoring paths still use the same child routers.
        chain = self
        if threshold is not None:
            chain = copy.copy(self)
            chain._call_threshold = threshold
        return await super(Chain, chain).acall(
            query, limit, threshold, return_utterances
        )

    async def _scores(self, query: str) -> dict[str, float]:
        return (await self._scores_many([query]))[0]

    async def _scores_many(self, queries: Sequence[str]) -> list[dict[str, float]]:
        return [r.scores for r in await self._chain(queries)]

    async def _results_many(
        self, queries: Sequence[str], return_utterances: bool = False
    ) -> list[QueryResult]:
        custom = await self._custom_results(Chain, queries)
        if custom is not None:
            return custom
        return await self._chain(queries, return_utterances=return_utterances)

    async def afit(
        self, X: Sequence[str], y: Sequence[str | None], method: Method = "platt"
    ) -> FitReport:
        # the calibrator helps decide which router answers, so a new one must not be
        # fitted on answers the old one chose. fit a copy without it, so calls made
        # meanwhile still use the old one
        bare = copy.copy(self)
        bare.calibrator = None
        report = await super(Chain, bare).afit(X, y, method)
        self.calibrator, self._fit_data = bare.calibrator, bare._fit_data
        return report

    async def _chain(
        self, queries: Sequence[str], return_utterances: bool = False
    ) -> list[QueryResult]:
        # each router scores, in one batch, only the queries the routers before it
        # weren't sure of
        out: dict[int, QueryResult] = {}
        pending = list(range(len(queries)))
        for r in self.routers:
            asked = r
            if self._call_threshold is not None and isinstance(r, Chain):
                # a chain inside this one decides when to stop by the same bar
                asked = copy.copy(r)
                asked._call_threshold = self._call_threshold
            results = await _results(
                asked, [queries[i] for i in pending], return_utterances
            )
            unsure = []
            for i, res in zip(pending, results):
                raw = res.scores
                if not raw:
                    out[i] = res
                    unsure.append(i)
                    continue
                probs = r._probs(raw)
                # the top route by raw score: a calibrator never reorders
                top = max(raw, key=raw.__getitem__)
                bar = self._call_threshold
                cleared = r._clears(raw, probs, top) if bar is None else None
                if cleared is None:
                    if bar is None:
                        bar = self.confidence_threshold
                    # after the chain's own calibration too, as the final check does, or
                    # the answer could be dropped with the next router never asked
                    cleared = bar is None or (
                        probs[top] >= bar and self._probs(probs)[top] >= bar
                    )
                if r is self.routers[-1] or cleared:
                    # in raw-score order, so routes the calibrator ties keep their order
                    order = sorted(raw, key=raw.__getitem__, reverse=True)
                    out[i] = QueryResult(
                        scores=JudgedScores(
                            {n: probs[n] for n in order},
                            cleared={
                                n: ok
                                for n in order
                                if (ok := r._clears(raw, probs, n)) is not None
                            },
                        ),
                        matched_utterances=res.matched_utterances,
                    )
                else:
                    unsure.append(i)
            pending = unsure
            if not pending:
                break
        return [out[i] for i in range(len(queries))]


class Merge(_Composite):
    """ask every router at once and take a weighted mean of their confidences per route.

    A route's bar is its own threshold, the highest if several routers set one, else the
    merge's `confidence_threshold`. The routers' own thresholds aren't used: they're for
    one router's confidence, not the mean.

    Matched utterances, when asked for, are every router's that has them, in router
    order. Each keeps its own router's raw score.
    """

    def __init__(
        self,
        routers: Sequence[BaseRouter],
        weights: list[float] | None = None,
        confidence_threshold: float | None = None,
    ):
        self.routers = list(routers)
        self.weights = [1.0] * len(self.routers) if weights is None else list(weights)
        self._shares()  # fail at construction, not at the first call
        super().__init__([], confidence_threshold)

    def _shares(self) -> list[float]:
        """each router's share of the mean, from the current `weights`."""
        weights = self.weights
        if len(weights) != len(self.routers):
            # zip would drop routers past a short list, and a long one only adds to the total
            raise ValueError(
                f"got {len(weights)} weights for {len(self.routers)} routers; "
                "give one weight per router"
            )
        if any(not (math.isfinite(w) and w >= 0) for w in weights) or not any(
            w > 0 for w in weights
        ):
            raise ValueError(
                f"weights must be finite, 0 or more, and not all 0, got {weights}"
            )
        # scaled by the largest first, so huge weights can't overflow the sum
        top = max(weights)
        scaled = [w / top for w in weights]
        total = sum(scaled)
        return [w / total for w in scaled]

    @property
    def routes(self) -> list[Route]:
        # the first router's routes, read live, so later index changes show through
        return self.routers[0].routes

    @routes.setter
    def routes(self, value: list[Route]) -> None:
        pass  # a merge holds no routes of its own

    def _bar(self, name: str) -> float | None:
        bar = _route_bar(self, name)
        return self.confidence_threshold if bar is None else bar

    @property
    def calibrated(self) -> bool:
        return all(r.calibrated for r in self.routers)

    async def _scores(self, query: str) -> dict[str, float]:
        return (await self._scores_many([query]))[0]

    async def _scores_many(self, queries: Sequence[str]) -> list[dict[str, float]]:
        return [r.scores for r in await self._merge(queries)]

    async def _results_many(
        self, queries: Sequence[str], return_utterances: bool = False
    ) -> list[QueryResult]:
        custom = await self._custom_results(Merge, queries)
        if custom is not None:
            return custom
        return await self._merge(queries, return_utterances=return_utterances)

    async def _merge(
        self, queries: Sequence[str], return_utterances: bool = False
    ) -> list[QueryResult]:
        # every router scores the whole batch at once, so an indexed router makes one
        # embed call for it rather than one per query
        shares = self._shares()  # before any router runs, so bad weights cost nothing
        results = await asyncio.gather(
            *(_results(r, queries, return_utterances) for r in self.routers)
        )
        out = []
        for per_router in zip(*results):
            probs = [r._probs(res.scores) for r, res in zip(self.routers, per_router)]
            names = dict.fromkeys(n for p in probs for n in p)
            matches: dict[str, list[MatchedUtterance]] | None = None
            for res in per_router:
                if res.matched_utterances is not None:
                    matches = matches if matches is not None else {}
                    for n, found in res.matched_utterances.items():
                        matches.setdefault(n, []).extend(found)
            out.append(
                QueryResult(
                    scores={
                        n: sum(w * p.get(n, 0.0) for w, p in zip(shares, probs))
                        for n in names
                    },
                    matched_utterances=matches,
                )
            )
        return out


def _drop_calibrator(router: BaseRouter) -> None:
    """after a failed route change, stop scoring through a calibrator fitted before it."""
    if router.calibrator is not None:
        logger.warning(
            f"a route change failed part way, so the {type(router).__name__}'s "
            "calibrator was dropped; call fit() again"
        )
        router.calibrator = None


def _route_bar(router: BaseRouter, name: str) -> float | None:
    """the highest threshold set on route `name` itself, in this router or those inside it."""
    if isinstance(router, (Chain, Merge)):
        bars = [_route_bar(r, name) for r in router.routers]
    else:
        bars = [r.confidence_threshold for r in router.routes if r.name == name]
    return max((b for b in bars if b is not None), default=None)


async def _results(
    router: BaseRouter, queries: Sequence[str], return_utterances: bool
) -> list[QueryResult]:
    if not return_utterances:
        # scores through the router's _scores_many, as before matches existed, so a
        # subclass that overrides it still decides what the composite sees
        return [QueryResult(scores=s) for s in await router._scores_many(queries)]
    return await router._results_many(queries, return_utterances=True)
