"""decision models served over HTTP at /v1/systemone (TypeSafe's Jev, and servers that copy it)."""

from __future__ import annotations

import asyncio
import os
import random
from typing import Any, ClassVar, Sequence

import aiohttp
from pydantic import Field, PrivateAttr

from semantic_router.decision_models.base import Answer, DecisionModel, Question


class _Retry(Exception):
    pass


def _keyed_legends(answers: dict[str, Answer]) -> dict[str, Answer]:
    # some servers (Nace Drex, by default) send a score's legend as a list in level
    # order; key it by level as Jev does, so every model answers in one shape
    for a in answers.values():
        legend = a.get("legend")
        if a.get("type") == "score" and isinstance(legend, list):
            a["legend"] = {str(i): name for i, name in enumerate(legend)}
    return answers


class SystemOneDecisionModel(DecisionModel):
    """any server that speaks /v1/systemone: Jev, Laya, Von, or one of your own.

    :param name: The model id sent with every request.
    :param base_url: The server; requests go to `{base_url}/v1/systemone`.
    :param api_key: Sent as a Bearer token. Read from `api_key_env` when not given;
        a server that needs no key gets no Authorization header.
    :param timeout: Seconds per request.
    :param retries: Retries on rate limits (429, 529), server errors and timeouts.
    :param concurrency: Requests in flight when answering many states at once. With
        one request per state, this caps a batch's throughput.
    :param session: An aiohttp session to use instead of the model's own (tests).
    """

    type: str = "systemone"
    base_url: str
    api_key: str | None = Field(default=None, exclude=True, repr=False)
    timeout: float = 10.0
    retries: int = 3
    concurrency: int = 8
    session: Any = Field(default=None, exclude=True, repr=False)

    # where to find the key when none is passed, and whether one is required
    api_key_env: ClassVar[str | None] = None
    requires_key: ClassVar[bool] = False

    _session: aiohttp.ClientSession | None = PrivateAttr(default=None)
    _loop: asyncio.AbstractEventLoop | None = PrivateAttr(default=None)
    _pid: int = PrivateAttr(default=0)  # the process that owns `_session`

    def model_post_init(self, __context: Any) -> None:
        self._pid = os.getpid()
        if self.api_key is None and self.api_key_env:
            self.api_key = os.environ.get(self.api_key_env) or None
        if self.api_key is None and self.requires_key:
            raise ValueError(f"pass api_key or set {self.api_key_env}")
        self._session = self.session

    @property
    def url(self) -> str:
        return f"{self.base_url.rstrip('/')}/v1/systemone"

    async def aask(
        self, state: object, questions: dict[str, Question]
    ) -> dict[str, Answer]:
        """answer several typed questions about one state in a single request."""
        loop = asyncio.get_running_loop()
        if (
            self._session is None
            or self._session.closed
            or self._loop not in (None, loop)
        ):
            # one pooled session per loop so repeated calls reuse the tls connection
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout)
            )
            self._pid = os.getpid()
        self._loop = loop
        body = {"state": state, "model": self.name, "questions": questions}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        for attempt in range(self.retries + 1):
            try:
                async with self._session.post(
                    self.url, json=body, headers=headers
                ) as r:
                    if r.status in (429, 529) or r.status >= 500:
                        raise _Retry(r.status)
                    if r.status != 200:
                        raise RuntimeError(f"systemone {r.status}: {await r.text()}")
                    return _keyed_legends((await r.json())["answers"])
            except (_Retry, asyncio.TimeoutError, aiohttp.ClientError):
                if attempt == self.retries:
                    raise
                # exponential backoff with jitter; the api asks for exactly this on 429/529
                await asyncio.sleep(0.25 * 2**attempt * (1 + random.random()))
        raise AssertionError("unreachable")

    async def aask_many(
        self, states: Sequence[object], questions: dict[str, Question]
    ) -> list[dict[str, Answer]]:
        # one request per state, at most `concurrency` in flight
        sem = asyncio.Semaphore(self.concurrency)

        async def one(state: object) -> dict[str, Answer]:
            async with sem:
                return await self.aask(state, questions)

        return list(await asyncio.gather(*(one(s) for s in states)))

    def _forget_inherited_session(self) -> bool:
        # a forked child inherits the session and the loop it lives on, but not the thread
        # running that loop, so nothing can be scheduled there. the sockets are shared with
        # the parent too: drop our reference and let the parent close them
        if self._pid == os.getpid():
            return False
        self._session = None
        self._loop = None
        self._pid = os.getpid()
        return True

    async def aclose(self) -> None:
        if self._forget_inherited_session():
            return
        if self._session is None or self._session.closed or self._loop is None:
            return
        if self._loop is asyncio.get_running_loop():
            await self._session.close()
        elif self._loop.is_closed() or not self._loop.is_running():
            # the loop that owned it is gone or idle, so nothing can run a graceful close
            # there from here: drop it and let the sockets go with garbage collection
            pass
        else:
            # the session lives on another live loop (the shared sync loop); close it there
            done = asyncio.run_coroutine_threadsafe(self._session.close(), self._loop)
            await asyncio.wrap_future(done)
        self._session = None

    def close(self) -> None:
        # imported here: the routers package imports this one
        from semantic_router.routers.base import run

        if self._forget_inherited_session():
            return
        loop = self._loop
        if self._session is None or self._session.closed or loop is None:
            return
        try:
            running: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if loop is running:
            # blocking here would stop the very loop that has to run the close
            raise RuntimeError(
                "this model's session belongs to the running event loop: "
                "use `await aclose()` here"
            )
        if running is None and not loop.is_running() and not loop.is_closed():
            # its loop is idle (a run_until_complete that returned), so close it there
            loop.run_until_complete(self._session.close())
            self._session = None
            return
        run(self.aclose())


class TypeSafeDecisionModel(SystemOneDecisionModel):
    """TypeSafe's Jev over its API. Reads `JEV_API_KEY` when no key is passed.

    :param name: The Jev model to call.
    """

    type: str = "typesafe"
    name: str = "jev-latest"
    base_url: str = "https://api.typesafe.ai"

    api_key_env: ClassVar[str | None] = "JEV_API_KEY"
    requires_key: ClassVar[bool] = True


class NaceDecisionModel(SystemOneDecisionModel):
    """nace.ai's Drex over its API. Reads `NACE_API_KEY` when no key is passed.

    :param name: The Drex model to call.
    """

    type: str = "nace"
    name: str = "drex-max"
    base_url: str = "https://console.nace.ai"

    api_key_env: ClassVar[str | None] = "NACE_API_KEY"
    requires_key: ClassVar[bool] = True


class DecisionModelsDecisionModel(SystemOneDecisionModel):
    """Decision Models' `/v1/systemone` API. Reads `DECISIONMODELS_API_KEY` when no key is passed.

    :param name: The Decision Models model to call.
    """

    type: str = "decisionmodels"
    name: str = "reax-1.5"
    base_url: str = "https://api.decisionmodels.io"
    timeout: float = 35.0

    api_key_env: ClassVar[str | None] = "DECISIONMODELS_API_KEY"
    requires_key: ClassVar[bool] = True
