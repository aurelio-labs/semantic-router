import asyncio
import base64
import hashlib
import json
import math
import os
from typing import Any, Dict, List, Literal, Optional, Tuple, Union, overload

import aiohttp
import numpy as np
import requests
from pydantic import BaseModel, Field

from semantic_router.index.base import (
    SR_ROUTE,
    SR_UTTERANCE,
    BaseIndex,
    IndexConfig,
    check_records,
    distance_to_score,
)
from semantic_router.linear import _validate_top_k
from semantic_router.schema import SparseEmbedding
from semantic_router.utils.logger import logger


def clean_route_name(route_name: str) -> str:
    # standardize route names
    return route_name.strip().replace(" ", "-")


def _legacy_ids(batch: List[Dict]) -> list[str]:
    """Pre-upgrade IDs used only the normalized prefix and utterance hash."""
    ids = []
    for record in batch:
        meta = record["metadata"]
        digest = hashlib.sha256(meta[SR_UTTERANCE].encode()).hexdigest()
        ids.append(f"{clean_route_name(meta[SR_ROUTE])}#{digest}")
    return ids


def _reuse_legacy_ids(batch: List[Dict], ids: list[str], fetched: Any) -> None:
    """Keep an existing key only for its original (route, utterance) pair."""
    for record, key in zip(batch, ids):
        old = getattr(fetched.vectors.get(key), "metadata", None) or {}
        meta = record["metadata"]
        if (
            old.get(SR_ROUTE) == meta[SR_ROUTE]
            and old.get(SR_UTTERANCE) == meta[SR_UTTERANCE]
        ):
            record["id"] = key


class DeleteRequest(BaseModel):
    ids: list[str] | None = None
    delete_all: bool = False
    namespace: str | None = None
    filter: dict[str, Any] | None = None


def build_records(
    embeddings: List[List[float]],
    routes: List[str],
    utterances: List[str],
    metadata_list: Optional[List[Dict[str, Any]]] = None,
    sparse_embeddings: Optional[List[SparseEmbedding]] = None,
) -> List[Dict]:
    """Build records for Pinecone upsert.

    :param embeddings: List of embeddings to upsert.
    :type embeddings: List[List[float]]
    :param routes: List of routes to upsert.
    :type routes: List[str]
    :param utterances: List of utterances to upsert.
    :type utterances: List[str]
    :param metadata_list: List of metadata to upsert.
    :type metadata_list: Optional[List[Dict[str, Any]]]
    :param sparse_embeddings: List of sparse embeddings to upsert.
    :type sparse_embeddings: Optional[List[SparseEmbedding]]
    :return: List of records to upsert.
    :rtype: List[Dict]
    """
    metadata_list = check_records(embeddings, routes, utterances, metadata_list)
    if sparse_embeddings is not None and len(sparse_embeddings) != len(embeddings):
        raise ValueError(
            f"sparse_embeddings length ({len(sparse_embeddings)}) must match "
            f"embeddings length ({len(embeddings)})."
        )
    sparse_values: List[Optional[SparseEmbedding]] = (
        list(sparse_embeddings)
        if sparse_embeddings is not None
        else [None] * len(embeddings)
    )
    return [
        PineconeRecord(
            values=vector,
            sparse_values=sparse.to_pinecone() if sparse is not None else None,
            route=route,
            utterance=utterance,
            metadata=metadata,
        ).to_dict()
        for vector, route, utterance, metadata, sparse in zip(
            embeddings, routes, utterances, metadata_list, sparse_values
        )
    ]


class PineconeRecord(BaseModel):
    id: str = ""
    values: List[float]
    sparse_values: Optional[dict[str, list]] = None
    route: str
    utterance: str
    metadata: Dict[str, Any] = {}  # Additional metadata dictionary

    def __init__(self, **data):
        """Initialize PineconeRecord.

        :param **data: Keyword arguments to pass to the BaseModel constructor.
        :type **data: dict
        """
        super().__init__(**data)
        clean_route = clean_route_name(self.route)
        # Keep prefix listing compatible. The shorter suffix cannot overlap a
        # legacy 64-digit hex digest or increase the maximum ID length.
        pair = json.dumps([self.route, self.utterance], separators=(",", ":"))
        digest = hashlib.sha256(pair.encode()).digest()
        self.id = f"{clean_route}#v2:{base64.urlsafe_b64encode(digest).decode()}"
        # Pinecone rejects null metadata values, so unset fields are left out
        self.metadata = {
            **{k: v for k, v in self.metadata.items() if v is not None},
            SR_ROUTE: self.route,
            SR_UTTERANCE: self.utterance,
        }

    def to_dict(self):
        """Convert PineconeRecord to a dictionary.

        :return: Dictionary representation of the PineconeRecord.
        :rtype: dict
        """
        d = {
            "id": self.id,
            "values": self.values,
            "metadata": self.metadata,
        }
        if self.sparse_values:
            d["sparse_values"] = self.sparse_values
        return d


# what Pinecone can score an index by
_METRICS = ("cosine", "dotproduct", "euclidean")


class PineconeIndex(BaseIndex):
    index_prefix: str = "semantic-router--"
    api_key: Optional[str] = None
    index_name: str = "index"
    dimensions: Union[int, None] = None
    metric: str = "dotproduct"
    cloud: str = "aws"
    region: str = "us-east-1"
    host: str = ""
    client: Any = Field(default=None, exclude=True)
    index: Optional[Any] = Field(default=None, exclude=True)
    ServerlessSpec: Any = Field(default=None, exclude=True)
    namespace: Optional[str] = ""
    base_url: Optional[str] = None
    headers: dict[str, str] = {}
    index_host: Optional[str] = "http://localhost:5080"
    init_async_index: bool = False
    _using_local_emulator: bool = False
    # whether `metric` has been taken from the stored index
    _metric_read: bool = False

    def __init__(
        self,
        api_key: Optional[str] = None,
        index_name: str = "index",
        dimensions: Optional[int] = None,
        metric: str = "dotproduct",
        cloud: str = "aws",
        region: str = "us-east-1",
        host: str = "",
        namespace: Optional[str] = "",
        base_url: Optional[str] = "https://api.pinecone.io",
        init_async_index: bool = False,
    ):
        """Initialize PineconeIndex.

        :param api_key: Pinecone API key.
        :type api_key: Optional[str]
        :param index_name: Name of the index.
        :type index_name: str
        :param dimensions: Dimensions of the index.
        :type dimensions: Optional[int]
        :param metric: Metric of the index.
        :type metric: str
        :param cloud: Cloud provider of the index.
        :type cloud: str
        :param region: Region of the index.
        :type region: str
        :param host: Host of the index.
        :type host: str
        :param namespace: Namespace of the index.
        :type namespace: Optional[str]
        :param base_url: Base URL of the Pinecone API.
        :type base_url: Optional[str]
        :param init_async_index: Whether to initialize the index asynchronously.
        :type init_async_index: bool
        """
        super().__init__()
        self.api_key = api_key or os.getenv("PINECONE_API_KEY")
        if not self.api_key:
            raise ValueError("Pinecone API key is required.")

        self.headers = {
            "Api-Key": self.api_key,
            "Content-Type": "application/json",
            "User-Agent": "source_tag=semanticrouter",
        }

        # Set base_url from env or argument
        if os.getenv("PINECONE_API_BASE_URL"):
            self.base_url = os.getenv("PINECONE_API_BASE_URL")
        else:
            self.base_url = base_url

        # Determine if using local emulator or cloud. Treat any http:// base URL
        # (or anything containing "localhost") as the local pinecone-local
        # emulator; cloud uses https://api.pinecone.io.
        if self.base_url and (
            self.base_url.startswith("http://") or "localhost" in self.base_url
        ):
            self.index_host = self.base_url
            self._using_local_emulator = True
        else:
            self.index_host = None  # Let Pinecone SDK handle host for cloud
            self._using_local_emulator = False

        if self.base_url and "api.pinecone.io" in self.base_url:
            self.headers["X-Pinecone-API-Version"] = "2024-07"

        # Preserve requested name for potential namespace use
        requested_index_name = index_name
        # Persist the originally requested index name for namespace isolation when reusing a shared index
        self._requested_index_name = requested_index_name
        self.index_name = index_name
        self.dimensions = dimensions
        self.metric = metric
        self.cloud = cloud
        self.region = region
        self.host = host
        self.namespace = namespace
        self.type = "pinecone"

        self.client = self._initialize_client(api_key=self.api_key)

        # If running against Pinecone Cloud and a shared index is provided via env,
        # reuse that index and push isolation to namespaces based on requested name
        if self.base_url and "api.pinecone.io" in self.base_url:
            shared_index = os.getenv("PINECONE_INDEX_NAME")
            if shared_index:
                shared_index = shared_index.strip()
                if shared_index:
                    self.index_name = shared_index
                    if not self.namespace:
                        # Use the originally requested index name to isolate data
                        self.namespace = requested_index_name

        # try initializing index
        if not init_async_index:
            self.index = self._init_index()

    def _initialize_client(self, api_key: Optional[str] = None):
        """Initialize the Pinecone client.

        :param api_key: Pinecone API key.
        :type api_key: Optional[str]
        :return: Pinecone client.
        :rtype: Pinecone
        """
        try:
            from pinecone import Pinecone, ServerlessSpec

            self.ServerlessSpec = ServerlessSpec
        except ImportError:
            raise ImportError(
                "Please install the Pinecone SDK v7+ to use PineconeIndex. "
                "You can install it with: `pip install 'semantic-router[pinecone]'`"
            )
        # The Pinecone SDK rejects host strings that don't contain "." or
        # "localhost" (see pinecone.pinecone.check_realistic_host). Local
        # emulator service aliases like "pinecone" fail that check, so disable
        # it when we know we're talking to a local emulator. The async client
        # re-imports the symbol via ``from .pinecone import check_realistic_host``
        # so we must patch both modules.
        if self._using_local_emulator:
            _noop = lambda host: None  # noqa: E731
            for _mod_name in ("pinecone.pinecone", "pinecone.pinecone_asyncio"):
                try:
                    import importlib

                    setattr(
                        importlib.import_module(_mod_name),
                        "check_realistic_host",
                        _noop,
                    )
                except (ImportError, AttributeError):
                    pass
        pinecone_args = {
            "api_key": api_key,
            "source_tag": "semanticrouter",
            "host": self.base_url,
        }
        if self.namespace:
            pinecone_args["namespace"] = self.namespace
        return Pinecone(**pinecone_args)  # type: ignore[arg-type]

    def _open_sync_index(self, name: str):
        """Open a sync Index handle, routing per-index traffic to the local
        emulator's data-plane port when in local-emulator mode.

        pinecone-local creates a separate HTTP server per index on ports 5081+.
        The SDK would otherwise default to HTTPS against that host, which the
        emulator does not serve.
        """
        if self._using_local_emulator:
            desc = self.client.describe_index(name)
            raw_host = getattr(desc, "host", None) or (
                desc.get("host") if isinstance(desc, dict) else None
            )
            if raw_host:
                per_index_host = (
                    raw_host
                    if str(raw_host).startswith("http")
                    else f"http://{raw_host}"
                )
                return self.client.Index(name, host=per_index_host)
        return self.client.Index(name)

    def _read_metric(self, metric: Any) -> None:
        """Take the metric from the index itself. It is fixed when the index is created,
        so an existing index may not use the one passed here."""
        if metric in _METRICS:
            self.metric = metric
        else:
            logger.warning(
                f"[PineconeIndex] Could not read the metric of index {self.index_name}; "
                f"scoring its matches as {self.metric}."
            )
        self._metric_read = True

    async def _aread_metric(self) -> None:
        """Read the metric for a query, which must go through even if this can't."""
        metric = None
        try:
            status, text = await self._async_get_index(self.index_name, timeout=5)
            reason = f"HTTP {status}"
            if status == 200:
                metric = json.loads(text)["metric"]
        except (
            aiohttp.ClientError,
            asyncio.TimeoutError,
            ValueError,
            KeyError,
            TypeError,
        ) as e:
            status, reason = 0, repr(e)
        refused = 400 <= status < 500 and status not in (408, 429)
        if refused or metric in _METRICS:
            self._read_metric(metric)
            return
        # anything else may pass, so the next query tries again
        logger.warning(
            f"[PineconeIndex] Could not read the metric of index {self.index_name} "
            f"({reason}); scoring this query's matches as {self.metric}."
        )

    def _scores(self, matches: Any) -> List[float]:
        """The score per match, higher is better. A euclidean index returns the squared
        distance, lowest best."""
        if self.metric == "euclidean":
            return [distance_to_score(math.sqrt(max(m["score"], 0))) for m in matches]
        return [m["score"] for m in matches]

    def _calculate_index_host(self):
        """Normalize self.index_host into a fully-qualified URL.

        Expects self.index_host to already hold the per-index host returned by
        describe_index (e.g. ``localhost:5081`` or ``idx-xxx.svc.pinecone.io``).
        Prepends ``http://`` for local-emulator mode (pinecone-local serves
        plain HTTP) and ``https://`` for cloud.
        """
        if self.index_host and not str(self.index_host).startswith("http"):
            scheme = "http" if self._using_local_emulator else "https"
            self.index_host = f"{scheme}://{self.index_host}"
        self._sdk_host_for_validation = self.index_host

    @staticmethod
    def _describe_index_stats_when_reachable(index, attempts: int = 8) -> dict:
        """Call ``describe_index_stats`` on a freshly opened index, retrying
        connection-level failures.

        Right after an index is created its data-plane host can take a moment
        to accept connections. pinecone-local in particular opens a new port
        per index, and that listener is not always up by the time
        ``create_index`` returns. Only connection errors are retried; anything
        else is raised immediately.
        """
        import time

        import urllib3
        from pinecone.utils.error_handling import ProtocolError

        transient = (ProtocolError, urllib3.exceptions.MaxRetryError, ConnectionError)
        for attempt in range(1, attempts + 1):
            try:
                return index.describe_index_stats()
            except transient:
                if attempt == attempts:
                    raise
                time.sleep(0.25 * attempt)
        raise RuntimeError("unreachable")  # pragma: no cover

    def _init_index(self, force_create: bool = False) -> Union[Any, None]:
        """Initializing the index can be done after the object has been created
        to allow for the user to set the dimensions and other parameters.

        If the index doesn't exist and the dimensions are given, the index will
        be created. If the index exists, it will be returned. If the index doesn't
        exist and the dimensions are not given, the index will not be created and
        None will be returned.

        :param force_create: If True, the index will be created even if the
            dimensions are not given (which will raise an error).
        :type force_create: bool, optional
        """
        dimensions_given = self.dimensions is not None
        opening = self.index is None
        if self.index is None:
            index_exists = self.client.has_index(name=self.index_name)
            if dimensions_given and not index_exists:
                logger.debug(
                    f"[PineconeIndex] Creating index: {self.index_name} with dimensions={self.dimensions}, metric={self.metric}, cloud={self.cloud}, region={self.region}"
                )
                try:
                    self.client.create_index(
                        name=self.index_name,
                        dimension=self.dimensions,
                        metric=self.metric,
                        spec=self.ServerlessSpec(cloud=self.cloud, region=self.region),
                    )
                    self._created_here = True
                except Exception as e:
                    # If index creation is forbidden (likely quota), surface a clear
                    # instruction to reuse an existing index instead of adding fallback logic.
                    from pinecone.exceptions import ForbiddenException

                    if isinstance(e, ForbiddenException):
                        raise RuntimeError(
                            "Pinecone index creation forbidden (likely quota). "
                            "Set PINECONE_INDEX_NAME to an existing index and rerun."
                        ) from e
                    raise
                logger.debug(
                    f"[PineconeIndex] Index created; proceeding without readiness wait: {self.index_name}"
                )
                index = self._open_sync_index(self.index_name)
                self.index = index
                self.dimensions = self._describe_index_stats_when_reachable(index)[
                    "dimension"
                ]
            elif index_exists:
                index = self._open_sync_index(self.index_name)
                self.index = index
                self.dimensions = self._describe_index_stats_when_reachable(index)[
                    "dimension"
                ]
            elif force_create and not dimensions_given:
                raise ValueError("Dimensions must be provided to create a new index.")
            else:
                index = self.index
                # Creation was not possible and index does not exist; give a clear error for cloud
                if (
                    self.base_url
                    and "api.pinecone.io" in self.base_url
                    and self.index is None
                ):
                    raise RuntimeError(
                        "Pinecone index unavailable and cannot be created due to quota. "
                        "Set PINECONE_INDEX_NAME to an existing index and rerun."
                    )
        else:
            index = self.index
        if self.index is not None and (opening or self.host == ""):
            desc = self.client.describe_index(self.index_name)
            self._read_metric(getattr(desc, "metric", None))
            # Get the data-plane host from describe; normalize scheme based on
            # whether we're talking to the local emulator (http) or cloud (https).
            if self.host == "":
                self.index_host = desc.host
            if self.host == "" and self.index_host:
                if str(self.index_host).startswith("http"):
                    self.host = str(self.index_host)
                elif self._using_local_emulator:
                    self.host = f"http://{self.index_host}"
                else:
                    self.host = f"https://{self.index_host}"
        logger.debug(
            f"[PineconeIndex] _init_index returning index: {self.index_name}, index={self.index}"
        )
        return index

    async def _init_async_index(self, force_create: bool = False):
        """Initializing the index can be done after the object has been created
        to allow for the user to set the dimensions and other parameters.

        If the index doesn't exist and the dimensions are given, the index will
        be created. If the index exists, it will be returned. If the index doesn't
        exist and the dimensions are not given, the index will not be created and
        None will be returned.

        This method is used to initialize the index asynchronously.

        :param force_create: If True, the index will be created even if the
            dimensions are not given (which will raise an error).
        :type force_create: bool, optional
        """
        index_stats = None
        # first try getting dimensions if needed
        if self.dimensions is None:
            # check if the index exists
            indexes = await self._async_list_indexes()
            index_names = [i["name"] for i in indexes["indexes"]]
            index_exists = self.index_name in index_names
            if index_exists:
                # we can get the dimensions from the index
                index_stats = await self._async_describe_index(self.index_name)
                self.dimensions = index_stats["dimension"]
            elif force_create:
                raise ValueError(
                    "Index could not be initialized. Init parameters: "
                    f"{self.index_name=}, {self.dimensions=}, {self.metric=}, "
                )
            else:
                # the index doesn't exist yet, and can't be created without dimensions
                return None
        # now check if we have dimensions
        if self.dimensions:
            # check if the index exists
            indexes = await self._async_list_indexes()
            index_names = [i["name"] for i in indexes["indexes"]]
            index_exists = self.index_name in index_names
            # if the index doesn't exist, we create it
            if not index_exists:
                # confirm if the index exists
                index_stats = await self._async_describe_index(self.index_name)
                # index_stats["status"] can be either a dict or an int (e.g. 404)
                index_status = index_stats.get("status", {})
                index_ready = (
                    index_status.get("ready", False)
                    if isinstance(index_status, dict)
                    else False
                )
                if (
                    index_ready == "true"
                    or isinstance(index_ready, bool)
                    and index_ready
                ):
                    # if the index is ready, we return it
                    self._read_metric(index_stats.get("metric"))
                    self.index_host = index_stats["host"]
                    self._calculate_index_host()
                    self.host = self.index_host
                    return index_stats
                else:
                    # if the index is not ready, we create it
                    await self._async_create_index(
                        name=self.index_name,
                        dimension=self.dimensions,
                        metric=self.metric,
                        cloud=self.cloud,
                        region=self.region,
                    )
                    # Proceed without readiness loop; caller will handle transient errors if any
                    index_stats = await self._async_describe_index(self.index_name)
                    # on a conflict, another process created it, maybe with another metric
                    self._read_metric(index_stats.get("metric"))
                    if index_stats.get("host"):
                        self.index_host = index_stats["host"]
                        self._calculate_index_host()
                        self.host = self.index_host
                    return index_stats
            else:
                # if the index exists, we return it
                index_stats = await self._async_describe_index(self.index_name)
                self._read_metric(index_stats.get("metric"))
                self.index_host = index_stats["host"]
                self._calculate_index_host()
                self.host = self.index_host
                return index_stats
        if index_stats:
            self.index_host = index_stats["host"]
            self._calculate_index_host()
            self.host = self.index_host
        else:
            self.host = ""

    # Only the handle that successfully created the index can rule out old IDs.
    _created_here: bool = False

    def _legacy_pages(self, batch: List[Dict]):
        if self._created_here:
            return
        # Bound fetch requests even for large upsert batches.
        for i in range(0, len(batch), 100):
            page = batch[i : i + 100]
            yield page, _legacy_ids(page)

    def _batch_upsert(self, batch: List[Dict]):
        """Helper method for upserting a single batch of records.

        :param batch: The batch of records to upsert.
        :type batch: List[Dict]
        """
        if self.index is not None:
            logger.debug(
                f"[PineconeIndex] Upserting to index: {self.index_name}, batch size: {len(batch)}"
            )
            self.index.upsert(vectors=batch, namespace=self.namespace)
            logger.debug(
                f"[PineconeIndex] Upsert succeeded for index: {self.index_name}"
            )
        else:
            raise ValueError("Index is None, could not upsert.")

    def add(
        self,
        embeddings: List[List[float]],
        routes: List[str],
        utterances: List[str],
        metadata_list: Optional[List[Dict[str, Any]]] = None,
        sparse_embeddings: Optional[List[SparseEmbedding]] = None,
        batch_size: int = 100,
        **kwargs,
    ):
        """Upsert vectors into Pinecone in batches, one per (route, utterance) pair.

        :param embeddings: List of embeddings to upsert.
        :type embeddings: List[List[float]]
        :param routes: List of routes to upsert.
        :type routes: List[str]
        :param utterances: List of utterances to upsert.
        :type utterances: List[str]
        :param metadata_list: List of metadata to upsert.
        :type metadata_list: Optional[List[Dict[str, Any]]]
        :param sparse_embeddings: List of sparse embeddings to upsert.
        :type sparse_embeddings: Optional[List[SparseEmbedding]]
        :param batch_size: Number of vectors to upsert in a single batch.
        :type batch_size: int, optional
        """
        vectors_to_upsert = build_records(
            embeddings=embeddings,
            routes=routes,
            utterances=utterances,
            metadata_list=metadata_list,
            sparse_embeddings=sparse_embeddings,
        )
        if not vectors_to_upsert:
            return
        if self.index is None:
            self.dimensions = self.dimensions or len(embeddings[0])
            self.index = self._init_index(force_create=True)
        if self.index is None:
            raise ValueError("Index is None, could not upsert.")
        for i in range(0, len(vectors_to_upsert), batch_size):
            batch = vectors_to_upsert[i : i + batch_size]
            for page, ids in self._legacy_pages(batch):
                fetched = self.index.fetch(
                    ids=list(dict.fromkeys(ids)), namespace=self.namespace
                )
                _reuse_legacy_ids(page, ids, fetched)
            self._batch_upsert(batch)

    async def aadd(
        self,
        embeddings: List[List[float]],
        routes: List[str],
        utterances: List[str],
        metadata_list: Optional[List[Dict[str, Any]]] = None,
        sparse_embeddings: Optional[List[SparseEmbedding]] = None,
        batch_size: int = 100,
        **kwargs,
    ):
        """Upsert vectors into Pinecone in batches, one per (route, utterance) pair.

        :param embeddings: List of embeddings to upsert.
        :type embeddings: List[List[float]]
        :param routes: List of routes to upsert.
        :type routes: List[str]
        :param utterances: List of utterances to upsert.
        :type utterances: List[str]
        :param metadata_list: List of metadata to upsert.
        :type metadata_list: Optional[List[Dict[str, Any]]]
        :param sparse_embeddings: List of sparse embeddings to upsert.
        :type sparse_embeddings: Optional[List[SparseEmbedding]]
        :param batch_size: Number of vectors to upsert in a single batch.
        :type batch_size: int, optional
        """
        vectors_to_upsert = build_records(
            embeddings=embeddings,
            routes=routes,
            utterances=utterances,
            metadata_list=metadata_list,
            sparse_embeddings=sparse_embeddings,
        )
        if not vectors_to_upsert:
            return
        # the index is created on first upsert, which needs the dimensions
        self.dimensions = self.dimensions or len(embeddings[0])
        for i in range(0, len(vectors_to_upsert), batch_size):
            batch = vectors_to_upsert[i : i + batch_size]
            await self._async_upsert(
                vectors=batch,
                namespace=self.namespace or "",
            )

    def _get_route_ids(self, route_name: str):
        """Get the IDs of the routes in the index.

        :param route_name: Name of the route to get the IDs for.
        :type route_name: str
        :return: List of IDs of the routes.
        :rtype: list[str]
        """
        clean_route = clean_route_name(route_name)
        ids, metadata = self._get_all(prefix=f"{clean_route}#", include_metadata=True)
        return [
            key for key, meta in zip(ids, metadata) if meta.get(SR_ROUTE) == route_name
        ]

    async def _async_get_route_ids(self, route_name: str):
        """Get the IDs of the routes in the index.

        :param route_name: Name of the route to get the IDs for.
        :type route_name: str
        :return: List of IDs of the routes.
        :rtype: list[str]
        """
        clean_route = clean_route_name(route_name)
        ids, metadata = await self._async_get_all(
            prefix=f"{clean_route}#", include_metadata=True
        )
        return [
            key for key, meta in zip(ids, metadata) if meta.get(SR_ROUTE) == route_name
        ]

    def _get_all(self, prefix: Optional[str] = None, include_metadata: bool = False):
        """Retrieves all vector IDs from the Pinecone index using pagination.

        :param prefix: The prefix to filter the vectors by.
        :type prefix: Optional[str]
        :param include_metadata: Whether to include metadata in the response.
        :type include_metadata: bool
        :return: A tuple containing a list of vector IDs and a list of metadata dictionaries.
        :rtype: tuple[list[str], list[dict]]
        """
        if self.index is None:
            self.index = self._init_index()
        if self.index is None:
            # the index doesn't exist yet, so it holds no records
            return [], []
        all_vector_ids = []
        metadata = []
        try:
            for ids in self.index.list(prefix=prefix, namespace=self.namespace):
                if not include_metadata:
                    all_vector_ids.extend(ids)
                    continue
                # one fetch per page of ids (at most 100), not one per id
                fetched = self.index.fetch(ids=list(ids), namespace=self.namespace)
                for id in ids:
                    vec = fetched.vectors.get(id)
                    if vec is None:
                        continue  # deleted between list and fetch
                    all_vector_ids.append(id)
                    metadata.append(getattr(vec, "metadata", None) or {})
        except Exception as e:
            from pinecone.exceptions import NotFoundException

            if isinstance(e, NotFoundException):
                # Index exists but is empty, treat as no vectors
                return [], []
            else:
                raise
        return all_vector_ids, metadata

    @staticmethod
    def _with_metadata(
        fetched: Any, route_name: str, metadata: Dict[str, Any]
    ) -> List[Dict]:
        """The fetched records of one route, ready to upsert with new metadata."""
        records = []
        for id, vec in fetched.vectors.items():
            old = getattr(vec, "metadata", None) or {}
            if old.get(SR_ROUTE) != route_name:
                continue  # "a b" and "a-b" share an id prefix
            record: Dict[str, Any] = {
                "id": id,
                "values": list(vec.values or []),
                "metadata": {
                    **{k: v for k, v in metadata.items() if v is not None},
                    SR_ROUTE: old[SR_ROUTE],
                    SR_UTTERANCE: old.get(SR_UTTERANCE, ""),
                },
            }
            sparse = getattr(vec, "sparse_values", None)
            if sparse is not None and sparse.indices:
                record["sparse_values"] = {
                    "indices": list(sparse.indices),
                    "values": list(sparse.values),
                }
            records.append(record)
        return records

    def update_metadata(self, route_name: str, metadata: Dict[str, Any]) -> None:
        """Replaces the metadata on every record of a route. Pinecone's own update can
        set metadata keys but not remove them, so the stored vectors are read and
        written back with the new metadata.

        :param route_name: Name of the route to update.
        :type route_name: str
        :param metadata: The new metadata.
        :type metadata: Dict[str, Any]
        """
        # _with_metadata checks the exact route on the fetched vectors.
        ids, _ = self._get_all(prefix=f"{clean_route_name(route_name)}#")
        for i in range(0, len(ids), 100):
            fetched = self.index.fetch(  # type: ignore[union-attr]
                ids=ids[i : i + 100], namespace=self.namespace
            )
            if records := self._with_metadata(fetched, route_name, metadata):
                self._batch_upsert(records)

    async def aupdate_metadata(self, route_name: str, metadata: Dict[str, Any]) -> None:
        """Async :meth:`update_metadata`.

        :param route_name: Name of the route to update.
        :type route_name: str
        :param metadata: The new metadata.
        :type metadata: Dict[str, Any]
        """
        ids, _ = await self._async_get_all(prefix=f"{clean_route_name(route_name)}#")
        if not ids:
            return
        from pinecone import PineconeAsyncio

        namespace = self.namespace or ""
        async with PineconeAsyncio(api_key=self.api_key) as apc:
            index_host = await self._resolve_async_index_host(apc)
            if not index_host:
                raise ValueError(
                    "Could not resolve Pinecone index host for async update"
                )
            async with apc.IndexAsyncio(host=index_host) as aindex:
                for i in range(0, len(ids), 100):
                    fetched = await aindex.fetch(
                        ids=ids[i : i + 100], namespace=namespace
                    )
                    if records := self._with_metadata(fetched, route_name, metadata):
                        await aindex.upsert(vectors=records, namespace=namespace)

    def delete(self, route_name: str) -> list[str]:
        """Delete specified route from index if it exists. Returns the IDs of the vectors
        deleted.

        :param route_name: Name of the route to delete.
        :type route_name: str
        :return: List of IDs of the vectors deleted.
        :rtype: list[str]
        """
        route_vec_ids = self._get_route_ids(route_name=route_name)
        if not route_vec_ids:
            return []
        if self.index is not None:
            if self.base_url and "api.pinecone.io" in self.base_url:
                self.index.delete(ids=route_vec_ids, namespace=self.namespace)
            else:
                # Use self.host (full per-index URL with scheme) rather than
                # self.index_host which may be the bare controller URL.
                response = requests.post(
                    f"{self.host}/vectors/delete",
                    json=DeleteRequest(
                        ids=route_vec_ids,
                        namespace=self.namespace,
                    ).model_dump(exclude_none=True),
                    timeout=10,
                )
                if response.status_code == 200:
                    logger.info(
                        f"Deleted {len(route_vec_ids)} vectors from index {self.index_name}."
                    )
                else:
                    error_message = response.text
                    raise Exception(
                        f"Failed to delete vectors: {response.status_code} : {error_message}"
                    )
            return route_vec_ids
        else:
            raise ValueError("Index is None, could not delete.")

    async def adelete(self, route_name: str) -> list[str]:
        """Asynchronously delete specified route from index if it exists. Returns the IDs
        of the vectors deleted.

        :param route_name: Name of the route to delete.
        :type route_name: str
        :return: List of IDs of the vectors deleted.
        :rtype: list[str]
        """
        if not (await self.ais_ready()):
            raise ValueError("Async index is not initialized.")
        route_vec_ids = await self._async_get_route_ids(route_name=route_name)
        if route_vec_ids:
            await self._async_delete(ids=route_vec_ids, namespace=self.namespace or "")
        return route_vec_ids

    def delete_all(self):
        """Delete all routes from index if it exists.

        :return: None
        :rtype: None
        """
        if self.index is not None:
            self.index.delete(delete_all=True, namespace=self.namespace)
        else:
            raise ValueError("Index is None, could not delete.")

    def describe(self) -> IndexConfig:
        """Describe the index.

        :return: IndexConfig
        :rtype: IndexConfig
        """
        if self.index is not None:
            stats = self.index.describe_index_stats()
            return IndexConfig(
                type=self.type,
                dimensions=stats["dimension"],
                vectors=self._vector_count(stats),
            )
        else:
            return IndexConfig(
                type=self.type,
                dimensions=self.dimensions or 0,
                vectors=0,
            )

    def is_ready(self) -> bool:
        """Checks if the index is ready to be used.

        :return: True if the index is ready, False otherwise.
        :rtype: bool
        """
        return self.index is not None

    @overload
    def query(
        self,
        vector: np.ndarray,
        top_k: int = 5,
        route_filter: Optional[List[str]] = None,
        sparse_vector: dict[int, float] | SparseEmbedding | None = None,
        return_utterances: Literal[False] = False,
    ) -> Tuple[np.ndarray, List[str]]: ...

    @overload
    def query(
        self,
        vector: np.ndarray,
        top_k: int = 5,
        route_filter: Optional[List[str]] = None,
        sparse_vector: dict[int, float] | SparseEmbedding | None = None,
        return_utterances: Literal[True] = ...,
    ) -> Tuple[np.ndarray, List[str], List[str]]: ...

    @overload
    def query(
        self,
        vector: np.ndarray,
        top_k: int = 5,
        route_filter: Optional[List[str]] = None,
        sparse_vector: dict[int, float] | SparseEmbedding | None = None,
        return_utterances: bool = ...,
    ) -> Tuple[np.ndarray, List[str]] | Tuple[np.ndarray, List[str], List[str]]: ...
    def query(
        self,
        vector: np.ndarray,
        top_k: int = 5,
        route_filter: Optional[List[str]] = None,
        sparse_vector: dict[int, float] | SparseEmbedding | None = None,
        return_utterances: bool = False,
    ) -> Tuple[np.ndarray, List[str]] | Tuple[np.ndarray, List[str], List[str]]:
        """Search the index for the query vector and return the top_k results.

        :param vector: The query vector to search for.
        :type vector: np.ndarray
        :param top_k: The number of top results to return, defaults to 5.
        :type top_k: int, optional
        :param route_filter: A list of route names to filter the search results, defaults to None.
        :type route_filter: Optional[List[str]], optional
        :param sparse_vector: An optional sparse vector to include in the query.
        :type sparse_vector: Optional[SparseEmbedding]
        :param return_utterances: If True, also return the matched utterance texts.
        :type return_utterances: bool
        :return: ``(scores, route_names)`` by default, or ``(scores, route_names, utterances)``
            when ``return_utterances=True``.
        :rtype: Tuple[np.ndarray, List[str]] | Tuple[np.ndarray, List[str], List[str]]
        :raises ValueError: If the index is not populated.
        """
        _validate_top_k(top_k)
        if self.index is None:
            raise ValueError("Index is not populated.")
        query_vector_list = vector.tolist()
        if route_filter is not None:
            filter_query = {"sr_route": {"$in": route_filter}}
        else:
            filter_query = None
        if sparse_vector is not None:
            if isinstance(sparse_vector, dict):
                sparse_vector = SparseEmbedding.from_dict(sparse_vector)
            if isinstance(sparse_vector, SparseEmbedding):
                # unnecessary if-statement but mypy didn't like this otherwise
                sparse_vector = sparse_vector.to_pinecone()
        results = self.index.query(
            vector=query_vector_list,
            sparse_vector=sparse_vector,
            top_k=top_k,
            filter=filter_query,
            include_metadata=True,
            namespace=self.namespace,
        )
        scores = self._scores(results["matches"])
        route_names = [result["metadata"]["sr_route"] for result in results["matches"]]
        if return_utterances:
            utterances = [
                str(result["metadata"].get("sr_utterance", ""))
                for result in results["matches"]
            ]
            return np.array(scores), route_names, utterances
        return np.array(scores), route_names

    @overload
    async def aquery(
        self,
        vector: np.ndarray,
        top_k: int = 5,
        route_filter: Optional[List[str]] = None,
        sparse_vector: dict[int, float] | SparseEmbedding | None = None,
        return_utterances: Literal[False] = False,
    ) -> Tuple[np.ndarray, List[str]]: ...

    @overload
    async def aquery(
        self,
        vector: np.ndarray,
        top_k: int = 5,
        route_filter: Optional[List[str]] = None,
        sparse_vector: dict[int, float] | SparseEmbedding | None = None,
        return_utterances: Literal[True] = ...,
    ) -> Tuple[np.ndarray, List[str], List[str]]: ...

    @overload
    async def aquery(
        self,
        vector: np.ndarray,
        top_k: int = 5,
        route_filter: Optional[List[str]] = None,
        sparse_vector: dict[int, float] | SparseEmbedding | None = None,
        return_utterances: bool = ...,
    ) -> Tuple[np.ndarray, List[str]] | Tuple[np.ndarray, List[str], List[str]]: ...
    async def aquery(
        self,
        vector: np.ndarray,
        top_k: int = 5,
        route_filter: Optional[List[str]] = None,
        sparse_vector: dict[int, float] | SparseEmbedding | None = None,
        return_utterances: bool = False,
    ) -> Tuple[np.ndarray, List[str]] | Tuple[np.ndarray, List[str], List[str]]:
        """Asynchronously search the index for the query vector and return the top_k results.

        :param vector: The query vector to search for.
        :type vector: np.ndarray
        :param top_k: The number of top results to return, defaults to 5.
        :type top_k: int, optional
        :param route_filter: A list of route names to filter the search results, defaults to None.
        :type route_filter: Optional[List[str]], optional
        :keyword sparse_vector: An optional sparse vector to include in the query.
        :type sparse_vector: Optional[dict]
        :param return_utterances: If True, also return the matched utterance texts.
        :type return_utterances: bool
        :return: ``(scores, route_names)`` by default, or ``(scores, route_names, utterances)``
            when ``return_utterances=True``.
        :rtype: Tuple[np.ndarray, List[str]] | Tuple[np.ndarray, List[str], List[str]]
        :raises ValueError: If the index is not populated.
        """
        _validate_top_k(top_k)
        if not (await self.ais_ready()):
            raise ValueError("Async index is not initialized.")
        if not self._metric_read:
            # given a host and dimensions, an async index is ready without a describe
            await self._aread_metric()
        query_vector_list = vector.tolist()
        if route_filter is not None:
            filter_query = {"sr_route": {"$in": route_filter}}
        else:
            filter_query = None
        # set sparse_vector_obj
        sparse_vector_obj: dict[str, Any] | None = None
        if sparse_vector is not None:
            if isinstance(sparse_vector, dict):
                sparse_vector_obj = SparseEmbedding.from_dict(
                    sparse_vector
                ).to_pinecone()
            if isinstance(sparse_vector, SparseEmbedding):
                # unnecessary if-statement but mypy didn't like this otherwise
                sparse_vector_obj = sparse_vector.to_pinecone()
        results = await self._async_query(
            vector=query_vector_list,
            sparse_vector=sparse_vector_obj,
            namespace=self.namespace or "",
            filter=filter_query,
            top_k=top_k,
            include_metadata=True,
        )
        scores = self._scores(results["matches"])
        route_names = [result["metadata"]["sr_route"] for result in results["matches"]]
        if return_utterances:
            utterances = [
                str(result["metadata"].get("sr_utterance", ""))
                for result in results["matches"]
            ]
            return np.array(scores), route_names, utterances
        return np.array(scores), route_names

    def delete_index(self):
        """Delete the index.

        :return: None
        :rtype: None
        """
        self.client.delete_index(self.index_name)
        # a recreated index gets a new data-plane host
        self.index = None
        self._created_here = False
        self.host = ""
        self._metric_read = False

    # __ASYNC CLIENT METHODS__
    async def adelete_index(self):
        """Asynchronously delete the index."""
        if not (await self.ais_ready()):
            raise ValueError("Async index is not initialized.")
        if not self.base_url:
            raise ValueError("base_url is not set for PineconeIndex.")

        async with aiohttp.ClientSession() as session:
            async with session.delete(
                f"{self.base_url}/indexes/{self.index_name}",
                headers=self.headers,
            ) as response:
                res = await response.json(content_type=None)
                if response.status != 202:
                    raise Exception(f"Failed to delete index: {response.status}", res)
        self.index = None
        self._created_here = False
        self.host = ""
        self._metric_read = False
        return res

    async def _async_query(
        self,
        vector: list[float],
        sparse_vector: dict[str, Any] | None = None,
        namespace: str = "",
        filter: Optional[dict] = None,
        top_k: int = 5,
        include_metadata: bool = False,
    ):
        """Asynchronously query the index for the query vector and return the top_k results.

        :param vector: The query vector to search for.
        :type vector: list[float]
        :param sparse_vector: The sparse vector to search for.
        :type sparse_vector: dict[str, Any] | None
        :param namespace: The namespace to search for.
        :type namespace: str
        :param filter: The filter to search for.
        :type filter: Optional[dict]
        :param top_k: The number of top results to return, defaults to 5.
        :type top_k: int, optional
        :param include_metadata: Whether to include metadata in the results, defaults to False.
        :type include_metadata: bool, optional
        """
        # Params now passed directly via SDK below
        if not (await self.ais_ready()):
            raise ValueError("Async index is not initialized.")
        # Use Pinecone async SDK instead of manual HTTP
        try:
            from pinecone import PineconeAsyncio
        except ImportError as e:
            raise ImportError(
                'Pinecone asyncio support not installed. Install with `pip install "pinecone[asyncio]"`.'
            ) from e

        async with PineconeAsyncio(api_key=self.api_key) as apc:
            index_host = await self._resolve_async_index_host(apc)
            if not index_host:
                raise ValueError(
                    "Could not resolve Pinecone index host for async query"
                )

            async with apc.IndexAsyncio(host=index_host) as aindex:
                return await aindex.query(
                    vector=vector,
                    sparse_vector=sparse_vector,
                    namespace=namespace,
                    filter=filter,
                    top_k=top_k,
                    include_metadata=include_metadata,
                )

    async def ais_ready(self, client_only: bool = False) -> bool:
        """Checks if class attributes exist to be used for async operations.

        :param client_only: Whether to check only the client attributes. If False
            attributes will be checked for both client and index operations. If True
            only attributes for client operations will be checked. Defaults to False.
        :type client_only: bool, optional
        :return: True if the class attributes exist, False otherwise.
        :rtype: bool
        """
        # first check client only attributes
        if not (self.cloud or self.region or self.base_url):
            return False
        if not client_only:
            # now check index attributes
            if not (
                self.index_name
                and self.dimensions
                and self.metric
                and self.host
                and self.host != ""
            ):
                # try to create index
                await self._init_async_index()
                if not (
                    self.index_name
                    and self.dimensions
                    and self.metric
                    and self.host
                    and self.host != ""
                ):
                    return False
        return True

    async def _async_list_indexes(self):
        """Asynchronously lists all indexes within the current Pinecone project.

        :return: List of indexes.
        :rtype: list[dict]
        """
        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"{self.base_url}/indexes",
                headers=self.headers,
            ) as response:
                if response.status != 200:
                    error_message = await response.text()
                    raise Exception(
                        f"Failed to list indexes: {response.status} : {error_message}"
                    )
                return await response.json(content_type=None)

    async def _async_upsert(
        self,
        vectors: list[dict],
        namespace: str = "",
    ):
        """Asynchronously upserts vectors into the index.

        :param vectors: The vectors to upsert.
        :type vectors: list[dict]
        :param namespace: The namespace to upsert the vectors into.
        :type namespace: str
        """
        if not (await self.ais_ready()):
            raise ValueError("Async index is not initialized.")

        # Params now passed directly via SDK below

        # Use Pinecone async SDK for upsert
        try:
            from pinecone import PineconeAsyncio
        except ImportError as e:
            raise ImportError(
                'Pinecone asyncio support not installed. Install with `pip install "pinecone[asyncio]"`.'
            ) from e

        async with PineconeAsyncio(api_key=self.api_key) as apc:
            index_host = await self._resolve_async_index_host(apc)
            if not index_host:
                raise ValueError(
                    "Could not resolve Pinecone index host for async upsert"
                )
            async with apc.IndexAsyncio(host=index_host) as aindex:
                for page, ids in self._legacy_pages(vectors):
                    fetched = await aindex.fetch(
                        ids=list(dict.fromkeys(ids)), namespace=namespace
                    )
                    _reuse_legacy_ids(page, ids, fetched)
                return await aindex.upsert(vectors=vectors, namespace=namespace)

    async def _async_create_index(
        self,
        name: str,
        dimension: int,
        cloud: str,
        region: str,
        metric: str = "dotproduct",
    ):
        """Asynchronously creates a new index in Pinecone.

        :param name: The name of the index to create.
        :type name: str
        :param dimension: The dimension of the index.
        :type dimension: int
        :param cloud: The cloud provider to create the index on.
        :type cloud: str
        :param region: The region to create the index in.
        :type region: str
        :param metric: The metric to use for the index, defaults to "dotproduct".
        :type metric: str, optional
        """
        params = {
            "name": name,
            "dimension": dimension,
            "metric": metric,
            "spec": {"serverless": {"cloud": cloud, "region": region}},
            "deletion_protection": "disabled",
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/indexes",
                json=params,
                headers=self.headers,
            ) as response:
                # 409: another process has just created it
                if response.status not in (200, 201, 409):
                    error_message = await response.text()
                    raise Exception(
                        f"Failed to create index: {response.status} : {error_message}"
                    )
                self._created_here = response.status != 409
                return await response.json(content_type=None)

    async def _async_delete(self, ids: list[str], namespace: str = ""):
        """Asynchronously deletes vectors from the index.

        :param ids: The IDs of the vectors to delete.
        :type ids: list[str]
        :param namespace: The namespace to delete the vectors from.
        :type namespace: str
        """
        params = {
            "ids": ids,
            "namespace": namespace,
        }
        if self.base_url and "api.pinecone.io" in self.base_url:
            if not self.host.startswith("http"):
                logger.error(f"host exists:{self.host}")
                self.host = f"https://{self.host}"
        elif self.host.startswith("localhost") and self.base_url:
            self.host = f"http://{self.base_url.split(':')[-2].strip('/')}:{self.host.split(':')[-1]}"

        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.host}/vectors/delete",
                json=params,
                headers=self.headers,
            ) as response:
                if response.status != 200:
                    error_message = await response.text()
                    raise Exception(
                        f"Failed to delete vectors: {response.status} : {error_message}"
                    )
                return await response.json(content_type=None)

    async def _async_describe_index(self, name: str):
        """Asynchronously describes the index.

        :param name: The name of the index to describe.
        :type name: str
        """
        _, text = await self._async_get_index(name)
        return json.loads(text) if text.strip() else None

    async def _async_get_index(
        self, name: str, timeout: float | None = None
    ) -> Tuple[int, str]:
        """The status and body of Pinecone's answer about an index.

        :param timeout: Seconds to wait, aiohttp's default (5 minutes) if None.
        """
        kwargs: dict = {}
        if timeout is not None:
            kwargs["timeout"] = aiohttp.ClientTimeout(total=timeout)
        async with aiohttp.ClientSession(**kwargs) as session:
            async with session.get(
                f"{self.base_url}/indexes/{name}",
                headers=self.headers,
            ) as response:
                return response.status, await response.text()

    async def _resolve_async_index_host(self, apc) -> Optional[str]:
        """Resolve the per-index data-plane host for async operations.

        Returns a fully-qualified URL (with http/https scheme) suitable for
        passing to ``apc.IndexAsyncio(host=...)``. Uses ``self.host`` when
        already known; otherwise looks up via ``describe_index``. Prepends
        ``http://`` for local-emulator mode (pinecone-local serves plain HTTP)
        and ``https://`` for cloud.
        """
        index_host: Optional[str] = self.host or None
        if not index_host:
            desc = await apc.describe_index(self.index_name)
            candidate = (
                desc.get("host")
                if isinstance(desc, dict)
                else getattr(desc, "host", None)
            )
            index_host = candidate if isinstance(candidate, str) else None
        if not index_host:
            return None
        if not index_host.startswith("http"):
            scheme = "http" if self._using_local_emulator else "https"
            index_host = f"{scheme}://{index_host}"
        return index_host

    async def _async_get_all(
        self, prefix: Optional[str] = None, include_metadata: bool = False
    ) -> tuple[list[str], list[dict]]:
        """Retrieves all vector IDs from the Pinecone index using pagination
        asynchronously.

        A 404 is treated as an empty index, matching the synchronous read.
        Other HTTP errors are raised rather than returning a partial result.

        :param prefix: The prefix to filter the vectors by.
        :type prefix: Optional[str]
        :param include_metadata: Whether to include metadata in the response.
        :type include_metadata: bool
        :return: A tuple containing a list of vector IDs and a list of metadata dictionaries.
        :rtype: tuple[list[str], list[dict]]
        """
        if not (await self.ais_ready()):
            # the index doesn't exist yet, so it holds no records
            return [], []

        all_vector_ids = []
        next_page_token = None

        if self.base_url and "api.pinecone.io" in self.base_url:
            if not self.host.startswith("http"):
                logger.error(f"host exists:{self.host}")
                self.host = f"https://{self.host}"

        elif self.host.startswith("localhost") and self.base_url:
            self.host = f"http://{self.base_url.split(':')[-2].strip('/')}:{self.host.split(':')[-1]}"

        list_url = f"{self.host}/vectors/list"
        params: dict = {}
        if prefix:
            params["prefix"] = prefix
        if self.namespace:
            params["namespace"] = self.namespace
        metadata = []

        async with aiohttp.ClientSession() as session:
            while True:
                if next_page_token:
                    params["paginationToken"] = next_page_token

                async with session.get(
                    list_url,
                    params=params,
                    headers=self.headers,
                ) as response:
                    if response.status == 404:
                        # Match _get_all: a missing index has no vectors, even
                        # if it disappeared after an earlier page was read.
                        return [], []
                    response.raise_for_status()

                    response_data = await response.json(content_type=None)

                vector_ids = [vec["id"] for vec in response_data.get("vectors", [])]
                if not vector_ids:
                    break

                if include_metadata:
                    # one fetch per page of ids (at most 100), not one per id
                    fetched = await self._async_fetch_metadata(vector_ids)
                    for id in vector_ids:
                        if id not in fetched:
                            continue  # deleted between list and fetch
                        all_vector_ids.append(id)
                        metadata.append(fetched[id])
                else:
                    all_vector_ids.extend(vector_ids)

                next_page_token = response_data.get("pagination", {}).get("next")
                if not next_page_token:
                    break

        return all_vector_ids, metadata

    async def _async_fetch_metadata(
        self,
        vector_ids: list[str],
        namespace: str | None = None,
    ) -> dict[str, dict]:
        """Fetch metadata for a batch of vector IDs asynchronously.

        :param vector_ids: The IDs of the vectors to fetch metadata for.
        :type vector_ids: list[str]
        :param namespace: The namespace to fetch metadata for.
        :type namespace: str | None
        :return: The metadata of each vector found, keyed by ID.
        :rtype: dict[str, dict]
        """
        if not (await self.ais_ready()):
            raise ValueError("Async index is not initialized.")
        # Use Pinecone async SDK to fetch metadata
        try:
            from pinecone import PineconeAsyncio
        except ImportError as e:
            raise ImportError(
                'Pinecone asyncio support not installed. Install with `pip install "pinecone[asyncio]"`.'
            ) from e
        async with PineconeAsyncio(api_key=self.api_key) as apc:
            index_host = await self._resolve_async_index_host(apc)
            if not index_host:
                raise ValueError(
                    "Could not resolve Pinecone index host for async fetch"
                )
            async with apc.IndexAsyncio(host=index_host) as aindex:
                data = await aindex.fetch(
                    ids=vector_ids, namespace=namespace or self.namespace or ""
                )
        return {
            id: getattr(vec, "metadata", None) or {} for id, vec in data.vectors.items()
        }

    def _vector_count(self, stats) -> int:
        """The number of vectors in the index's namespace.

        Pinecone reports the default namespace as "" and leaves out namespaces that
        hold no vectors, or the whole map when none do.

        :param stats: The response of describe_index_stats.
        :return: The number of vectors in the namespace.
        :rtype: int
        """
        if not stats or "namespaces" not in stats:
            return 0
        namespace_stats = stats["namespaces"].get(self.namespace or "")
        return namespace_stats["vector_count"] if namespace_stats else 0

    def __len__(self):
        """Returns the total number of vectors in the index. If the index is not initialized
        returns 0.

        :return: The total number of vectors.
        :rtype: int
        """
        if self.index is None:
            logger.warning("Index is not initialized, returning 0")
            return 0
        return self._vector_count(self.index.describe_index_stats())

    async def alen(self):
        """Async version of __len__. Returns the total number of vectors in the index.
        If the index is not initialized, initializes it first or returns 0.

        :return: The total number of vectors.
        :rtype: int
        """
        if not await self.ais_ready():
            logger.warning("Index is not ready, returning 0")
            return 0

        return self._vector_count(await self._async_describe_index_stats())

    async def _async_describe_index_stats(self):
        """Async version of describe_index_stats.

        :return: Index statistics.
        :rtype: dict
        """
        # Use Pinecone async SDK to describe index stats
        try:
            from pinecone import PineconeAsyncio
        except ImportError as e:
            raise ImportError(
                'Pinecone asyncio support not installed. Install with `pip install "pinecone[asyncio]"`.'
            ) from e
        async with PineconeAsyncio(api_key=self.api_key) as apc:
            index_host = await self._resolve_async_index_host(apc)
            async with apc.IndexAsyncio(host=index_host) as aindex:
                return await aindex.describe_index_stats(namespace=self.namespace)
