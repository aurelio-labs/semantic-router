"""a router that scores by similarity between the query and stored example utterances."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from typing import Callable, Literal, Sequence

import numpy as np

from semantic_router.calibration import Calibrator, Method
from semantic_router.encoders import DenseEncoder, SparseEncoder
from semantic_router.encoders.base import (
    AsymmetricDenseMixin,
    AsymmetricSparseMixin,
    FittableMixin,
)
from semantic_router.index import BaseIndex, HybridLocalIndex, LocalIndex
from semantic_router.index.base import _takes_utterances, to_routes
from semantic_router.linear import _validate_top_k
from semantic_router.route import Route
from semantic_router.routers.base import (
    BaseRouter,
    FitReport,
    QueryResult,
    in_sync_call,
)
from semantic_router.schema import MatchedUtterance, SparseEmbedding, Utterance
from semantic_router.utils.logger import logger

Kind = Literal["queries", "documents"]
Aggregation = Literal["mean", "max", "sum"]
_AGG: dict[str, Callable[[list[float]], float]] = {
    "mean": lambda v: float(np.mean(v)),
    "max": max,
    "sum": sum,
}
_SPARSE_FIT = "sr_sparse_fit"


def _encode(enc: DenseEncoder | SparseEncoder, texts: list[str], kind: Kind) -> list:
    # asymmetric encoders embed queries and documents differently; the rest have one path
    if isinstance(enc, (AsymmetricDenseMixin, AsymmetricSparseMixin)):
        return (
            enc.encode_queries(texts)
            if kind == "queries"
            else enc.encode_documents(texts)
        )
    return enc(texts)


async def _aencode(
    enc: DenseEncoder | SparseEncoder, texts: list[str], kind: Kind
) -> list:
    if in_sync_call():
        # a sync call: use the encoder's sync client, so its async one never binds to
        # the shared loop
        return await asyncio.to_thread(_encode, enc, texts, kind)
    try:
        if isinstance(enc, (AsymmetricDenseMixin, AsymmetricSparseMixin)):
            return await (
                enc.aencode_queries(texts)
                if kind == "queries"
                else enc.aencode_documents(texts)
            )
        return await enc.acall(texts)
    except NotImplementedError:
        # no async path on this encoder: run the sync one in a thread so the loop stays free
        return await asyncio.to_thread(_encode, enc, texts, kind)


def _record_metadata(route: Route, sparse_fit: str | None = None) -> dict:
    # route-level fields ride on every record, so the index alone can rebuild the route
    meta = dict(route.metadata)
    if route.description is not None:
        meta["sr_description"] = route.description
    if route.confidence_threshold is not None:
        meta["sr_confidence_threshold"] = route.confidence_threshold
    if sparse_fit is not None:
        meta[_SPARSE_FIT] = sparse_fit
    return meta


def _outdated(rows: list[Utterance], routes: list[Route]) -> list[Route]:
    """the given routes that have a stored row with other settings."""
    stored: dict[str, list[dict]] = {}
    for row in rows:
        # the fit mark is about the row's vector, not one of the route's settings
        meta = {k: v for k, v in row.metadata.items() if k != _SPARSE_FIT}
        stored.setdefault(row.route, []).append(meta)
    return [
        r
        for r in routes
        if any(meta != _record_metadata(r) for meta in stored.get(r.name, []))
    ]


def _fit_version(encoder: SparseEncoder, routes: list[Route]) -> int | list | None:
    if not isinstance(encoder, FittableMixin):
        return None
    return encoder._fit_version([str(u) for r in routes for u in r.utterances])


def _fit_fingerprint(encoder: SparseEncoder, routes: list[Route]) -> str:
    texts = sorted(str(u) for route in routes for u in route.utterances)
    kind = f"{type(encoder).__module__}.{type(encoder).__qualname__}"
    key: list = [kind, texts]
    # only when there is one, so the marks of unaffected indexes stay as they were
    if (version := _fit_version(encoder, routes)) is not None:
        key.append(version)
    return hashlib.sha256(json.dumps(key).encode("utf-8")).hexdigest()


def _held(stored: dict[str, Route], route: Route) -> bool:
    """the index holds `route` already: its fields as given, and every utterance."""
    old = stored.get(route.name)
    return (
        old is not None
        and {str(u) for u in route.utterances} <= {str(u) for u in old.utterances}
        and route.model_dump(exclude={"utterances"})
        == old.model_dump(exclude={"utterances"})
    )


def _merge(stored: list[Route], new: list[Route]) -> list[Route]:
    """the routes the index holds once `new` is upserted onto `stored`: a new route
    replaces a stored one's fields, and their utterances add up."""
    merged = {r.name: r for r in stored}
    for r in new:
        old = merged.get(r.name)
        if old is not None:
            extra = [u for u in r.utterances if u not in old.utterances]
            r = r.model_copy(update={"utterances": list(old.utterances) + extra})
        merged[r.name] = r
    return list(merged.values())


class IndexedRouter(BaseRouter):
    def __init__(
        self,
        encoder: DenseEncoder,
        routes: Sequence[Route] = (),
        index: BaseIndex | None = None,
        sparse_encoder: SparseEncoder | None = None,
        alpha: float = 0.7,
        top_k: int | None = 5,
        aggregation: Aggregation = "mean",
        confidence_threshold: float | None = None,
        calibrator: Calibrator | None = None,
        refresh_interval: float | None = None,
    ):
        # the routes as last read from the index, and when (time.monotonic)
        self._cache: dict[str, Route] = {}
        self._read_at = 0.0
        super().__init__(routes, confidence_threshold, calibrator)
        self.encoder = encoder
        self.sparse_encoder = sparse_encoder
        self.alpha = alpha
        self.top_k = top_k
        self.aggregate = _AGG[aggregation]
        # seconds a call trusts the cached routes before re-reading the index; None never
        # re-reads, so only refresh() and this router's own add / remove do
        self.refresh_interval = refresh_interval
        # `is None`, not `or`: an empty index has len 0, so `or` would swap it for a local one
        if index is None:
            index = HybridLocalIndex() if sparse_encoder else LocalIndex()
        self.index = index
        _validate_top_k(
            top_k, allow_none=isinstance(index, (LocalIndex, HybridLocalIndex))
        )
        # build synchronously so a constructed router is ready to call; the given routes
        # are upserted onto whatever the index already holds
        given = list(routes)
        stored = (
            self._stored()
            if given or isinstance(self.sparse_encoder, FittableMixin)
            else []
        )
        self._upsert(stored, given)
        if not isinstance(self.sparse_encoder, FittableMixin):
            # the utterances given were just written with their route's settings; its
            # other stored rows still hold the old ones
            written = {(r.name, str(u)) for r in given for u in r.utterances}
            rest = [u for u in stored if (u.route, str(u.utterance)) not in written]
            for route in _outdated(rest, given):
                try:
                    self.index.update_metadata(route.name, _record_metadata(route))
                except NotImplementedError:
                    _warn_settings_kept(self.index, route.name)
        self.refresh()

    @property
    def routes(self) -> list[Route]:
        """the routes in the index, as last read from it.

        the index is the only place routes are written, and this view is only ever filled
        from it: on build, after this router's add / remove, on refresh(), and per call
        once the cache is older than refresh_interval. a route another router wrote shows
        up here after a refresh, but a query finds it in the index straight away.
        """
        return list(self._cache.values())

    @routes.setter
    def routes(self, routes: list[Route]) -> None:
        # BaseRouter assigns routes on init and remove; an indexed router writes them to
        # the index (_index, _on_add, _on_remove) and reads them back, so there is
        # nothing to keep here
        pass

    def refresh(self) -> None:
        """re-read the routes from the index, picking up other writers' changes."""
        self._fill(self.index.get_routes())

    async def arefresh(self) -> None:
        """re-read the routes from the index, picking up other writers' changes."""
        self._fill(await self._aget_routes())

    async def _aget_routes(self) -> list[Route]:
        # a sync call uses the index's sync client (see in_sync_call)
        if in_sync_call():
            return await asyncio.to_thread(self.index.get_routes)
        return await self.index.aget_routes()

    def _fill(self, routes: list[Route]) -> None:
        # one assignment, so a concurrent call sees either the old routes or the new
        self._cache = {r.name: r for r in routes}
        self._read_at = time.monotonic()

    def _stale(self) -> bool:
        return (
            self.refresh_interval is not None
            and time.monotonic() - self._read_at >= self.refresh_interval
        )

    def _bar(self, name: str) -> float | None:
        # same rule as BaseRouter._bar, by name from the cache. a route that isn't cached
        # yet (another router added it) is held to the router's threshold until a refresh
        route = self._cache.get(name)
        if route is not None and route.confidence_threshold is not None:
            return route.confidence_threshold
        return self.confidence_threshold

    def _records(
        self, routes: list[Route], sparse_fit: str | None = None
    ) -> dict | None:
        """everything index.add takes for `routes`, encoded; None if there is nothing."""
        names = [r.name for r in routes for _ in r.utterances]
        # encoders get the utterances as given (images for multimodal routes), the index text
        items = [u for r in routes for u in r.utterances]
        if not items:
            return None
        sparse = (
            _encode(self.sparse_encoder, items, "documents")
            if self.sparse_encoder
            else None
        )
        return dict(
            embeddings=_encode(self.encoder, items, "documents"),
            routes=names,
            utterances=[str(u) for u in items],
            metadata_list=[
                _record_metadata(r, sparse_fit) for r in routes for _ in r.utterances
            ],
            sparse_embeddings=sparse,
        )

    def _index(self, routes: list[Route]) -> None:
        # encode everything before the index is written, so a failed encode writes nothing
        if (records := self._records(routes)) is not None:
            self.index.add(**records)

    def _upsert(
        self, stored_rows: list[Utterance], routes: list[Route], rewrite: bool = False
    ) -> None:
        """write `routes` onto the `stored` ones (the index's routes, read fresh).

        a fitted sparse model (TF-IDF, BM25) refits on the merged corpus. it fits on the
        utterances alone, whatever their order, so the same corpus gives the same model
        and the stored rows stay valid: only routes the index doesn't hold yet are
        written. new utterances move the vocabulary, so then every row is encoded again
        and upserted over the old one. Each row also carries a fingerprint of the
        fit; rows whose fingerprints differ from each other or from the current fit
        are rewritten too, so a reopen repairs a write that failed part way (an
        index with no fingerprints at all, written before they existed, is trusted
        until its next full rewrite stamps it, unless the encoder now fits its corpus
        differently). ids are
        deterministic, so nothing is deleted, and a failed encode leaves the index as
        it was.
        """
        if not isinstance(self.sparse_encoder, FittableMixin):
            self._index(routes)
            return
        stored = to_routes(stored_rows)
        corpus = _merge(stored, routes)
        if not corpus:
            return
        fingerprint = _fit_fingerprint(self.sparse_encoder, corpus)
        pairs = {(r.name, str(u)) for r in stored for u in r.utterances}
        grows = any((r.name, str(u)) not in pairs for r in routes for u in r.utterances)
        marks = {row.metadata.get(_SPARSE_FIT) for row in stored_rows}
        # rows written before fingerprints existed carry none: trust them as before
        # rather than re-encode a whole index on upgrade. from then on a mixed or
        # changed mark means a write failed part way
        legacy = marks == {None} and _fit_version(self.sparse_encoder, corpus) is None
        stale = grows or (not legacy and marks != {fingerprint})
        held = {r.name: r for r in stored}
        merged = {r.name: r for r in corpus}
        # a changed route is written whole, so all its rows get its new fields
        changed = [
            merged[n]
            for n in dict.fromkeys(r.name for r in routes if not _held(held, r))
        ]
        # an unmarked index is stamped whole the first time anything is written to it,
        # so a partly stamped one always means a failed write
        todo = corpus if stale or rewrite or (legacy and changed) else changed
        self.sparse_encoder.fit(corpus)
        try:
            records = self._records(todo, fingerprint)
        except BaseException:
            # the index is as it was: put back the model its rows were encoded with
            if stored:
                self.sparse_encoder.fit(stored)
            raise
        # a write that fails part way keeps the new model: it is what the rows already
        # written hold, and what a retried add() writes everywhere
        if records is not None:
            self.index.add(**records)

    def _stored(self) -> list[Utterance]:
        """every row in the index, read fresh. a custom index may only list its routes:
        then there are no rows to compare, and a dense router just writes what it's given.
        a fitted sparse encoder can't do without them."""
        try:
            return self.index.get_utterances()
        except NotImplementedError:
            if isinstance(self.sparse_encoder, FittableMixin):
                raise
            return []

    async def _astored(self) -> list[Utterance]:
        try:
            return await self.index.aget_utterances()
        except NotImplementedError:
            if isinstance(self.sparse_encoder, FittableMixin):
                raise
            return []

    async def _on_add(self, routes: list[Route]) -> None:
        # read the stored routes fresh: another router may have written since this one
        stored = (
            await asyncio.to_thread(self._stored)
            if in_sync_call()
            else await self._astored()
        )
        if isinstance(self.sparse_encoder, FittableMixin):
            await asyncio.to_thread(self._upsert, stored, routes, True)
        else:
            await self._add_dense(stored, routes)
        await self.arefresh()

    async def _add_dense(self, stored: list[Utterance], routes: list[Route]) -> None:
        # a route with new settings has them updated in place, so only the utterances
        # the index doesn't hold are encoded. an image is always encoded: the index
        # keeps its text form, which can't tell whether it's the same image
        changed = {r.name: r for r in _outdated(stored, routes)}
        held = {(u.route, u.utterance) for u in stored if isinstance(u.utterance, str)}
        new = [
            r.model_copy(
                update={
                    "utterances": [
                        u
                        for u in r.utterances
                        if not isinstance(u, str) or (r.name, u) not in held
                    ]
                }
            )
            if r.name in changed
            else r
            for r in routes
        ]
        await asyncio.to_thread(self._index, new)
        for name, route in changed.items():
            meta = _record_metadata(route)
            try:
                if in_sync_call():
                    await asyncio.to_thread(self.index.update_metadata, name, meta)
                else:
                    await self.index.aupdate_metadata(name, meta)
            except NotImplementedError:
                _warn_settings_kept(self.index, name)

    async def _on_remove(self, name: str) -> None:
        records = None
        stored: list[Route] = []
        rest: list[Route] = []
        if isinstance(self.sparse_encoder, FittableMixin):
            # fewer utterances move a fitted vocabulary too, so the remaining rows are
            # encoded with the refit model before anything is deleted. they are written
            # even when the route is already gone, so a retry after a failed write
            # finishes the job: ids are deterministic, so it only overwrites
            rows = (
                await asyncio.to_thread(self.index.get_utterances)
                if in_sync_call()
                else await self.index.aget_utterances()
            )
            stored = to_routes(rows)
            rest = [r for r in stored if r.name != name]
            if rest and None in {row.metadata.get(_SPARSE_FIT) for row in rows}:
                # rows without a fit mark (an index written before marks existed, or one
                # whose marking failed part way): mark them all on the current fit first,
                # so a write that fails after the delete leaves marks a reopen sees as
                # stale. the vectors don't change, only their metadata
                await asyncio.to_thread(self._upsert, rows, [], True)
            if rest:
                self.sparse_encoder.fit(rest)
                try:
                    fingerprint = _fit_fingerprint(self.sparse_encoder, rest)
                    records = await asyncio.to_thread(self._records, rest, fingerprint)
                except BaseException:
                    self.sparse_encoder.fit(stored)
                    raise
        deleted = False
        try:
            if in_sync_call():
                await asyncio.to_thread(self.index.delete, name)
            else:
                await self.index.adelete(name)
            deleted = True
            if records is not None:
                await asyncio.to_thread(self.index.add, **records)
        except BaseException:
            if records is not None:
                # match what a reopen fits on: the routes the index holds now
                self.sparse_encoder.fit(rest if deleted else stored)
            raise
        await self.arefresh()

    async def _query(
        self,
        dense: list[float],
        sparse: SparseEmbedding | None,
        return_utterances: bool = False,
    ) -> QueryResult:
        vec = np.array(dense)
        if sparse is not None:
            # convex mix: alpha on dense, the rest on sparse, summed inside the hybrid index.
            # the index keeps the query's length, so make it unit length before weighting
            vec = vec / (np.linalg.norm(vec) or 1.0) * self.alpha
            sparse = SparseEmbedding.from_dict(
                {k: v * (1 - self.alpha) for k, v in sparse.to_dict().items()}
            )
        sync = in_sync_call()
        kwargs: dict = {"vector": vec, "top_k": self.top_k, "sparse_vector": sparse}
        # a custom index written before return_utterances existed doesn't take it:
        # ask only an index that does, so nothing is searched twice
        if return_utterances and _takes_utterances(
            self.index.query if sync else self.index.aquery
        ):
            kwargs["return_utterances"] = True
        result: tuple
        if sync:
            result = await asyncio.to_thread(lambda: self.index.query(**kwargs))
        else:
            result = await self.index.aquery(**kwargs)
        scores, names = result[0], result[1]
        matches: dict[str, list[MatchedUtterance]] | None = None
        if return_utterances:
            if len(result) == 3:
                matches = {}
                for n, sc, u in zip(names, scores, result[2]):
                    matches.setdefault(n, []).append(
                        MatchedUtterance(text=str(u), score=float(sc), route=n)
                    )
                for found in matches.values():
                    # best first: some indexes return their hits worst first
                    found.sort(key=lambda m: m.score, reverse=True)
            else:
                _warn_no_utterances(self.index)
        # every cached route scores, 0.0 if it isn't a hit; a hit on a route that isn't
        # cached yet still counts, because the search always runs against the index
        hits: dict[str, list[float]] = {name: [] for name in self._cache}
        for n, sc in zip(names, scores):
            hits.setdefault(n, []).append(float(sc))
        return QueryResult(
            scores={n: self.aggregate(v) if v else 0.0 for n, v in hits.items()},
            matched_utterances=matches,
        )

    async def afit(
        self, X: Sequence[str], y: Sequence[str | None], method: Method = "platt"
    ) -> FitReport:
        stored = {str(u) for r in self.routes for u in r.utterances}
        overlap = sum(q in stored for q in X)
        if overlap:
            # a stored utterance matches itself at ~1.0, so fitting on it teaches the
            # calibrator that real queries (which never score that high) are unsure
            logger.warning(
                f"{overlap}/{len(X)} training queries are stored utterances; they match "
                "themselves at ~1.0, so the calibrator will under-rate real queries, which "
                "score lower. fit on held-out queries."
            )
        return await super().afit(X, y, method)

    async def _scores(self, query: str) -> dict[str, float]:
        return (await self._scores_many([query]))[0]

    async def _scores_many(self, queries: Sequence[str]) -> list[dict[str, float]]:
        return [r.scores for r in await self._search_many(queries)]

    async def _results_many(
        self, queries: Sequence[str], return_utterances: bool = False
    ) -> list[QueryResult]:
        custom = await self._custom_results(IndexedRouter, queries)
        if custom is not None:
            return custom
        return await self._search_many(queries, return_utterances=return_utterances)

    async def _search_many(
        self, queries: Sequence[str], return_utterances: bool = False
    ) -> list[QueryResult]:
        # one encoder call for the whole batch, then a cheap index query per vector
        texts = list(queries)
        if self._stale():
            # re-read the routes alongside the embedding call, so it adds no latency
            dense, _ = await asyncio.gather(
                _aencode(self.encoder, texts, "queries"), self.arefresh()
            )
        else:
            dense = await _aencode(self.encoder, texts, "queries")
        sparse = (
            await _aencode(self.sparse_encoder, texts, "queries")
            if self.sparse_encoder
            else [None] * len(texts)
        )
        return list(
            await asyncio.gather(
                *(
                    self._query(d, s, return_utterances=return_utterances)
                    for d, s in zip(dense, sparse)
                )
            )
        )


def _warn_settings_kept(index: BaseIndex, name: str) -> None:
    logger.warning(
        f"{type(index).__name__} can't update a stored route in place, so {name!r} keeps "
        "its old confidence_threshold, description and metadata. implement "
        "update_metadata on the index, or remove the route and add it again."
    )


_warned: set[type] = set()


def _warn_no_utterances(index: BaseIndex) -> None:
    if type(index) not in _warned:
        _warned.add(type(index))
        logger.warning(
            f"{type(index).__name__} doesn't return matched utterances, so "
            "matched_utterances stays None"
        )
