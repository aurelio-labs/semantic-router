"""embed every question model_routing.py needs, once, into a local cache.

usage: uv run python benchmarks/model_routing_embed.py --dry-run   # counts tokens, no api call
       uv run python benchmarks/model_routing_embed.py             # needs OPENAI_API_KEY

only the questions' text is sent: no scores, costs or labels. a question longer than MAX_TOKENS
is embedded by its first MAX_TOKENS tokens. each batch is saved as it arrives, so a rerun embeds
only what's missing and a finished cache makes no call. it stops before any call if the estimate,
plus what earlier runs spent, is over BUDGET.
"""

from __future__ import annotations

import argparse
import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import tiktoken
from model_routing_data import CACHE, load

MODEL = "text-embedding-3-small"
PRICE = 0.02 / 1e6  # $ per token
BUDGET = 2.00
MAX_TOKENS = 2000
BATCH_TOKENS, BATCH_TEXTS = 100_000, 1000
DB = CACHE / "embeddings.sqlite"


def key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def connect() -> sqlite3.Connection:
    db = sqlite3.connect(DB)
    db.execute(
        "create table if not exists vecs (key text primary key, tokens int, vec blob)"
    )
    db.execute("create table if not exists spend (tokens int)")
    return db


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="count tokens and stop")
    args = ap.parse_args()

    texts = {
        r["text"] for name in ("llmrouterbench", "routerbench") for r in load(name)
    }
    db = connect()
    have = {k for (k,) in db.execute("select key from vecs")}
    todo = sorted(t for t in texts if key(t) not in have)
    enc = tiktoken.get_encoding("cl100k_base")
    # cut by characters first: tokenising a 900k-character prompt to keep 2,000 tokens is slow
    ids = [
        e[:MAX_TOKENS]
        for e in enc.encode_ordinary_batch(
            [t[: MAX_TOKENS * 40] for t in todo], num_threads=4
        )
    ]
    n = sum(map(len, ids))
    spent = db.execute("select coalesce(sum(tokens), 0) from spend").fetchone()[0]
    print(f"{len(texts)} distinct questions, {len(have)} cached, {len(todo)} to embed")
    print(f"cut to {MAX_TOKENS} tokens: {sum(len(i) == MAX_TOKENS for i in ids)}")
    print(
        f"tokens to send: {n:,} = ${n * PRICE:.4f}; spent before: ${spent * PRICE:.4f}"
    )
    if (n + spent) * PRICE > BUDGET:
        raise SystemExit(f"over the ${BUDGET:.2f} budget: nothing was sent")
    if args.dry_run or not todo:
        return

    batches: list[list[int]] = [[]]
    size = 0
    for i, e in enumerate(ids):
        if size + len(e) > BATCH_TOKENS or len(batches[-1]) == BATCH_TEXTS:
            batches.append([])
            size = 0
        batches[-1].append(i)
        size += len(e)

    from openai import OpenAI

    client = OpenAI(max_retries=8)  # reads OPENAI_API_KEY

    def embed(batch: list[int]):
        return batch, client.embeddings.create(
            model=MODEL, input=[ids[i] for i in batch]
        )

    with ThreadPoolExecutor(4) as pool:
        for done, f in enumerate(
            as_completed([pool.submit(embed, b) for b in batches]), 1
        ):
            batch, res = f.result()
            assert len(res.data) == len(batch)
            db.executemany(
                "insert or replace into vecs values (?, ?, ?)",
                [
                    (
                        key(todo[batch[d.index]]),
                        len(ids[batch[d.index]]),
                        np.asarray(d.embedding, np.float32).tobytes(),
                    )
                    for d in res.data
                ],
            )
            db.execute("insert into spend values (?)", (res.usage.total_tokens,))
            db.commit()
            if done % 10 == 0 or done == len(batches):
                print(f"{done}/{len(batches)} batches")
    total = db.execute("select sum(tokens) from spend").fetchone()[0]
    print(f"done: {total:,} tokens billed in all, ${total * PRICE:.4f}. cache: {DB}")


if __name__ == "__main__":
    main()
