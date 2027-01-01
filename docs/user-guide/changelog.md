---
title: Changelog
description: What changed in each Semantic Router release.
---

### v1.7.0

`1.7.0` lets local indexes return every match, updates a stored route's settings when you add it again, and fixes eight bugs. Check these before you upgrade:

- **You use a `Chain` that has its own `confidence_threshold` and a calibrator, fitted or loaded:** it can now ask a later router where it used to return no route.
- **You pass `threshold=` to a `Chain` call:** it now also decides whether the next router is asked, so a call can return a different route or ask more or fewer routers.
- **You pass a `top_k` below 1:** that's now an error. Use `None` for every result on a local index, or a positive integer on a remote one.
- **You add routes that are already stored, with new settings:** on a dense router the new settings now take effect.
- **You add a route to a `DecisionRouter` under a name it already has:** the new route now replaces the old one.

If none of these is you, there's nothing to change in code written for `1.6.0`.

#### New: `top_k=None` returns every result

- `LocalIndex`, `HybridLocalIndex` and an `IndexedRouter` that uses one accept `top_k=None`, which is useful for reranking. Saving and loading the router keeps it. The remote indexes need a number, so `None` raises an error there. ([#900](https://github.com/aurelio-labs/semantic-router/issues/900), [#924](https://github.com/aurelio-labs/semantic-router/pull/924))
- A `top_k` below 1 raises a `ValueError` on every index. On local indexes, `0` used to return everything by accident.

#### New: Adding a stored route again updates its settings

- On a dense `IndexedRouter`, adding a route that was already in the index kept its old `confidence_threshold`, `description` and `metadata`. They're now updated on the stored records, and only new utterances are encoded. ([#890](https://github.com/aurelio-labs/semantic-router/pull/890))
- Building a router on an existing index updates the settings too. As before, it also encodes the utterances you pass.
- Indexes have new `update_metadata()` and `aupdate_metadata()` methods. They're optional on a custom index: without them, a stored route keeps its old settings and the router logs a warning. An index that can't list its records with `get_utterances()` works as before, with no warning.

#### Fix: A fitted chain asks the next router instead of dropping its answer

- A `Chain` with its own `confidence_threshold` could stop at a router, lower that router's confidence with its own calibration, and then return no route. It now moves on to the next router. This applies when the router it stopped at has no threshold of its own for that route. ([#905](https://github.com/aurelio-labs/semantic-router/issues/905), [#931](https://github.com/aurelio-labs/semantic-router/pull/931))
- **What to do:** nothing is required, but check the results and the cost, because later routers can be asked more often. If you fit the chain with `fit()` or `afit()`, calibrate each router in it first. Chains without a calibrator behave as before.

#### Fix: A chain follows the `threshold=` of a call when it decides to stop

- `chain(query, threshold=0.9)` used the configured thresholds to decide when to stop, and applied `0.9` only to the final answer. It could return no route without asking a later router that was sure enough. The call's threshold now decides both, in nested chains too. Calls without `threshold=` behave as before. ([#942](https://github.com/aurelio-labs/semantic-router/pull/942))

#### Fix: Deleting a Pinecone route no longer deletes its namesakes

- On `PineconeIndex`, deleting the route `a` also deleted a route called `a#b`. Only the route you name is deleted now. Routes that were already deleted this way have to be added again. ([#922](https://github.com/aurelio-labs/semantic-router/issues/922), [#923](https://github.com/aurelio-labs/semantic-router/pull/923))

#### Fix: Adding a route again to a `DecisionRouter` replaces it

- Both copies used to stay in `routes`, and the old `confidence_threshold` still decided. The new route now replaces the old one whole and keeps its place. This covers `add()`, `aadd()`, and a list that names the same route twice, where the last one wins. ([#919](https://github.com/aurelio-labs/semantic-router/issues/919), [#933](https://github.com/aurelio-labs/semantic-router/pull/933))

#### Fix: `OpenAIEncoder` truncates long texts that contain special tokens

- A text over the token limit that contained a special token such as `<|endoftext|>` raised a `ValueError`. It's now truncated like any other long text. ([#936](https://github.com/aurelio-labs/semantic-router/pull/936))

#### Fix: `BM25Encoder` handles documents with no known words

- With `b=1.0`, or when no stored utterance had a word the tokenizer knows, a document with no known words was encoded as `NaN`. It now gets zero weights. ([#939](https://github.com/aurelio-labs/semantic-router/pull/939))

#### Fix: `BM25Encoder` no longer needs gigabytes for large route sets

- `fit()` and `encode_documents()` built a table of every utterance against the whole vocabulary. For 1,000 utterances with the default tokenizer, peak memory falls from about 1 GB to 2 MB. Scores are unchanged. ([#945](https://github.com/aurelio-labs/semantic-router/pull/945))
- With a tokenizer of your own, an id that isn't a whole number or is outside its `vocab_size` raises an error.

#### Fix: Deleting from a `QdrantIndex` before the first `add()` does nothing

- `delete()` and `adelete()` raised an error when the collection didn't exist yet. ([#943](https://github.com/aurelio-labs/semantic-router/pull/943))

### v1.6.0

`1.6.0` fixes two bugs in hybrid routing, and each can change which route you get:

- **You use a hybrid router with a dense encoder that doesn't return unit-length vectors,** and `alpha` is above 0: scores change, so check your thresholds again.
- **You open an index filled by `1.5.1` or earlier with a `BM25Encoder` that has a non-default `k1` or `b`, or a custom tokenizer:** the index is encoded again once.

If neither of these is you, there's nothing to change in code written for `1.5.1`.

#### Fix: Long embeddings no longer drown out keywords

- A hybrid `IndexedRouter` multiplied its dense score by the length of the query's embedding. With an encoder whose vectors aren't unit length, the sparse side then hardly counted, whatever `alpha` was. The query is now made unit length first, so with a `HybridLocalIndex` the dense score is `alpha` times the cosine similarity. ([#912](https://github.com/aurelio-labs/semantic-router/issues/912), [#913](https://github.com/aurelio-labs/semantic-router/pull/913))
- **What to do:** if your hybrid router uses such an encoder with `alpha` above 0, check `confidence_threshold` again on the router and its routes, and call `fit()` again if the router is calibrated. Dense-only routers score as before. Stored vectors don't change, so there's no index to rebuild. Encoders that return unit vectors score as before.
- On a hybrid `PineconeIndex`, the length of the *stored* vectors still counts, because Pinecone scores hybrid queries by dot product. For scores that don't depend on length there, use an encoder that returns unit vectors.

#### Fix: Changed BM25 settings no longer misroute on a stored index

- Opening a stored hybrid index with a `BM25Encoder` that has another `k1`, `b` or tokenizer kept the old sparse rows, which didn't match the new queries, so the wrong route could win. The router now encodes every stored utterance again once, dense and sparse. ([#914](https://github.com/aurelio-labs/semantic-router/pull/914))
- An index filled by `1.5.1` or earlier is encoded again once, the first time a `1.6.0` router with non-default settings opens it. Opening an index that was filled with the same default settings and routes writes nothing. If several processes share an affected index, upgrade them together: `1.5.1` would encode it back.
- **What to do:** if you filled an index with your own settings on `1.5.1` or earlier, and now open it with the defaults, rebuild it. Older releases didn't record the settings, so the router can't tell.

### v1.5.1

`1.5.1` fixes five bugs in calibration, sync calls after a fork, hybrid routing with BM25, and `PineconeIndex`. There's nothing to change in code written for `1.5.0`.

#### Fixes

- Sync calls work in a forked process, as with `gunicorn --preload` or Celery's prefork pool. After one sync call in the parent, every sync call in a child used to wait forever. Closing a `SystemOneDecisionModel` in a child also returns now, with uvloop too, and leaves the parent's connections open. ([#888](https://github.com/aurelio-labs/semantic-router/issues/888), [#889](https://github.com/aurelio-labs/semantic-router/pull/889))
- `fit(method="platt")` calibrates scores that cover a wide range. With scores spread over tens or more, as with `aggregation="sum"` or dot products of vectors that aren't unit length, confidences used to end up at 0 or 1. If that's your router, call `fit()` again. ([#910](https://github.com/aurelio-labs/semantic-router/pull/910))
- A calibrated router that has a route removed and added again, under the same name, gets that route's labels back when it refits. They used to count as "no route", which lowered the route's confidence. If the new route means something else, call `fit()` again. ([#907](https://github.com/aurelio-labs/semantic-router/issues/907), [#908](https://github.com/aurelio-labs/semantic-router/pull/908))
- A hybrid router with a `BM25Encoder` answers an empty or whitespace-only query from its dense scores. It used to raise an `IndexError`. ([#915](https://github.com/aurelio-labs/semantic-router/pull/915))
- `PineconeIndex` counts its vectors correctly when its namespace is empty or is the default one. `describe()` used to raise a `KeyError`, and `len(index)` returned 0 for the default namespace when `namespace` was `None`. ([#911](https://github.com/aurelio-labs/semantic-router/pull/911))

### v1.5.0

`1.5.0` has three fixes, and each can change which route you get:

- **You use the Euclidean or Manhattan metric** on Pinecone, Qdrant or Postgres: the right route now wins, but scores change, so set your thresholds again.
- **You combine routers with `Chain` or `Merge`** and set different thresholds in them: a `Chain` now uses the threshold of the router that answered, and a `Merge` the highest threshold set on each route.
- **You use `TfidfEncoder`** on text with curly quotes, dashes, or Arabic or other non-ASCII punctuation: the index is encoded again once.

If none of these is you, there's nothing to change in code written for `1.4.1`.

#### Fix: The closest route wins on distance metrics

- With `euclidean` or `manhattan`, `PineconeIndex`, `QdrantIndex` and `PostgresIndex` returned the distance as the score, so the least similar route won. A distance `d` now comes back as `1 / (1 + d)`, as `MongoDbIndex` already did: an exact match scores 1, and a higher score is always a better match. (Pinecone has no Manhattan metric.) ([#898](https://github.com/aurelio-labs/semantic-router/issues/898), [#899](https://github.com/aurelio-labs/semantic-router/pull/899))
- **What to do:** if you use either metric, set `confidence_threshold` again on your router and routes, and call `fit()` again if the router is calibrated. Stored vectors don't change, so there's no index to rebuild. Cosine and dot product scores stay the same.
- `QdrantIndex` and `PineconeIndex` score by the metric the stored index was created with, even if you open it with another `metric`. `QdrantIndex` makes one extra request for this, on its first query. An async `PineconeIndex` given a `host` and `dimensions` looks the metric up on its first query. If it can't, it logs a warning and uses the `metric` you passed; after a temporary failure, the next query tries again.

#### Fix: TF-IDF removes punctuation in every script

- `TfidfEncoder` used to remove only ASCII punctuation, so `الكتاب؟` and `الكتاب` counted as different words, and so did `“novel”` and `novel`. It now removes all Unicode punctuation. ([#894](https://github.com/aurelio-labs/semantic-router/pull/894))
- A hybrid index with such punctuation in its utterances is encoded again once, dense and sparse, the first time a `1.5.0` router opens it. Without that, its stored rows would no longer match the queries. Other indexes open with no writes. If several processes share an affected index, upgrade them together: `1.4.1` would encode it back.

#### Fix: The answering router's threshold counts in a `Chain`

- `Chain` and `Merge` looked thresholds up in their first router. A `Chain` could drop a route that a later router had accepted, or return one it had rejected. ([#822](https://github.com/aurelio-labs/semantic-router/issues/822), [#903](https://github.com/aurelio-labs/semantic-router/pull/903))
- In a `Chain`, a route now has to clear its own threshold in the router that answered, else that router's, else the chain's.
- In a `Merge`, a route has to clear its own threshold, whichever router sets it (the highest wins), else the merge's. The routers' own `confidence_threshold`s aren't used, as before.
- A `threshold` you pass with a call still wins over all of these.

### v1.4.1

`1.4.1` fixes five bugs in local routing, saved router files, the Bedrock encoder, and the Pinecone and Qdrant indexes. There's nothing to change in code written for `1.4.0`.

#### Fixes

- A stored embedding of all zeros now scores 0 in `LocalIndex`, and 0 on the dense side of `HybridLocalIndex`. It used to score NaN, which ranked above an exact match, so the query went to the wrong route or to none. A query embedding of all zeros scores 0 against every row in `LocalIndex`. ([#892](https://github.com/aurelio-labs/semantic-router/issues/892), [#893](https://github.com/aurelio-labs/semantic-router/pull/893))
- A router saved with a `LiteLLMEncoder` keeps the provider in its model name (`mistral/mistral-embed`), so the file loads again. A file saved by an earlier version has only `mistral-embed`: add the provider back by hand, or save the router again. ([#887](https://github.com/aurelio-labs/semantic-router/pull/887))
- `BedrockEncoder` passes `False` and `0` in `model_kwargs` to Amazon Titan models. They used to be dropped, so with Titan Text Embeddings V2, `encoder(docs=docs, model_kwargs={"normalize": False})` still returned normalized vectors. This affects direct calls to the encoder: a router doesn't pass `model_kwargs`. ([#885](https://github.com/aurelio-labs/semantic-router/pull/885))
- `PineconeIndex` raises when an async list or create request fails, with the HTTP status and response body. A wrong API key used to end in `KeyError: 'indexes'`, and a failed create left the index without a host. A 409 with a JSON body on create is still accepted: another process has just created the index, so it's looked up and used. ([#897](https://github.com/aurelio-labs/semantic-router/pull/897))
- `QdrantIndex` with a `namespace` counts only that namespace in `len(index)` and `index.describe().vectors`. Both used to count the whole collection. ([#891](https://github.com/aurelio-labs/semantic-router/pull/891))

### v1.4.0

`1.4.0` types the answers a `DecisionRouter` gives. At runtime they're the same plain dicts as before. One change affects Nace Drex users, and anyone using a System One server that sends score legends as lists: a `legend` now comes back keyed by level, so read `legend["0"]` where you read `legend[0]`.

#### Feature: Typed decision answers

- `DecisionRouter.aask()` now returns `dict[str, TypedAnswer]`. Each answer is a `ChoiceAnswer`, `NoulAnswer` or `ScoreAnswer`, so your editor and type checker know its keys. Check `answer["type"]` first to narrow it. All four are exported from `semantic_router.decision_models`. ([#882](https://github.com/aurelio-labs/semantic-router/pull/882), towards [#755](https://github.com/aurelio-labs/semantic-router/issues/755))
- The answers are still the plain dicts the model returns, and `noul` stays the key for a yes/no answer. Custom decision models keep their `aask()` return type, `dict[str, Answer]`, so nothing to change there.

#### Fix: Keyed score legends from System One servers

- `SystemOneDecisionModel` and its subclasses (`TypeSafeDecisionModel`, `NaceDecisionModel`) now turn a score answer's list `legend` into one keyed by level (`{"0": "calm", "1": "angry"}`), as Jev and GLiNER2 send it. Nace Drex sends a list by default, and since `1.3.0` that list was passed through. This applies to any System One server that sent a list. ([#883](https://github.com/aurelio-labs/semantic-router/pull/883))
- A custom model that implements `DecisionModel.aask()` itself returns its own answers, so its legends are whatever it sends.

### v1.3.1

`1.3.1` fixes one bug in hybrid routers that use a fitted sparse encoder (`BM25Encoder`, `TfidfEncoder`). There's nothing to change in code written for `1.3.0`.

#### Fix: Reopening repairs a write that failed part way

- Every stored row now records which fit of the sparse encoder it was encoded with, in a reserved `sr_sparse_fit` metadata key that never appears in route metadata. If an `add()` or `remove()` failed part way and was never retried, the next router opened on that index finds the rows that don't match and re-encodes them in place. Before, it kept their stale sparse vectors until the next write. A consistent index still opens with no writes. ([#873](https://github.com/aurelio-labs/semantic-router/issues/873))
- Indexes written before `1.3.1` have no fit marks. They open as before, with nothing re-encoded on upgrade. The first write to one marks every row. An `add()` re-encoded every row already. A change to an existing route now re-encodes the whole index once, and if rows will remain, the first `remove()` marks the whole index before deleting and rewrites the surviving rows afterward.
- The mark covers the encoder's class and the utterances it was fitted on, not its settings. If you change a BM25 or TF-IDF setting on an existing index without changing its utterances, rebuild the index.

### v1.3.0

`1.3.0` adds one decision model. There are no breaking changes, and nothing to change in code written for `1.2.0`.

#### Feature: Nace Drex

- `NaceDecisionModel` calls nace.ai's Drex over the same `/v1/systemone` API as Jev. Pass it as `DecisionRouter(model=NaceDecisionModel(), routes=routes)`. It reads its key from `NACE_API_KEY`, and router files save it as `type: nace`. ([#825](https://github.com/aurelio-labs/semantic-router/issues/825))

### v1.2.0

`1.2.0` adds one feature: a router can tell you which stored utterances matched a query. It's off by default: code written for `1.1.3` keeps working, and a call that doesn't ask runs no extra search. `RouteChoice` has a new `matched_utterances` field, so `model_dump()` and JSON output include `matched_utterances: None`.

#### Feature: Matched utterances

- `router(query, return_utterances=True)` (and `acall`) fills each `RouteChoice.matched_utterances` with the stored utterances behind it, as `MatchedUtterance(text, score, route)`. Scores are the index's raw similarity scores, never calibrated. Use it to debug a misroute or tune a threshold. ([#479](https://github.com/aurelio-labs/semantic-router/issues/479))
- `matched_utterances` is `None` when you didn't ask, when nothing cleared the threshold, or when the router can't say (a `DecisionRouter`, or a custom index that doesn't return utterances). It's `[]` when you asked but none of the route's utterances were in the index's `top_k` hits.
- An `IndexedRouter` lists each route's matches best first. `Chain` gives the matches of the router that answered. `Merge` gives every sub-router's, router by router in the order you passed them (so not sorted across routers), each with its own router's score.
- Every built-in index takes `return_utterances=True` on `query` and `aquery`, and then returns `(scores, routes, utterances)`. Without it, they return `(scores, routes)` as before.
- A custom index whose `query` doesn't take `return_utterances` keeps working: the router routes as before, leaves `matched_utterances` as `None`, and logs a warning once per index class.
- A custom router that implements `_scores` keeps working. To return matches from your own router, override the new `_results_many(queries, return_utterances)` hook, which returns a `QueryResult` per query.

### v1.1.3

`1.1.3` fixes bugs in five encoders, in hybrid routers reusing an index, in `Chain` and `Merge`, in the Pinecone and Qdrant indexes, in calibration, and in router files on Windows. It also patches locked dependencies with security advisories. Check the two **Stricter** changes below, and router files saved on Windows before `1.1.3` in a legacy encoding, which may need converting to UTF-8.

#### Fixes

- `OpenAIEncoder` and `AzureOpenAIEncoder` send at most 2,048 texts per request, OpenAI's limit for one embeddings call, and return the embeddings in input order. Each request retries on its own.
- `VoyageEncoder` sends at most 1,000 texts per request, Voyage's limit.
- `GoogleEncoder` sends at most 250 texts per request, and one per request for `gemini-embedding` models, which take a single text. It used to send every text in one request, which Vertex AI rejects for large route sets.
- `OllamaEncoder` and `GoogleEncoder` now have an async `acall`. Async routers already ran their sync methods in a worker thread, so routing behaves as before; `acall` can now be called directly. Ollama keeps one async client per event loop, so repeated `asyncio.run()` calls work. Google runs its sync client in a worker thread and batches as above.
- `AzureOpenAIEncoder` raises a clear `ValueError` before any call for an empty list, an empty string, or an item that isn't a string, as `OpenAIEncoder` does since `1.1.2`. It used to retry, then fail with the API's error. **Stricter:** a bare string, outside the `List[str]` signature, now raises too.
- A hybrid `IndexedRouter` (TF-IDF or BM25) built on an index that already holds routes refits its sparse encoder and rewrites the stored rows when the new routes bring new utterances. The stored rows used to keep the old vocabulary, so queries were misrouted. Reopening an index with the routes it already holds writes nothing. `add()` and `remove()` encode every row before writing anything. `add()` writes over the stored rows by id. `remove()` deletes the removed route, then writes the remaining rows over by id. On Pinecone, `add()` on a hybrid router no longer deletes the whole index, with every other namespace in it. If encoding fails, the index is left as it was. ([#854](https://github.com/aurelio-labs/semantic-router/issues/854))
- `Chain` passes a query on to its next router when a router returns no candidates. It used to raise `ValueError` from `max()`. If every router returns nothing, the chain returns an empty `RouteChoice()`.
- `Merge` raises a `ValueError` unless there is one weight per router, each finite and at least 0, adding up to more than 0. A short list used to drop the routers past its end, a long one lowered every confidence, and weights adding up to 0 raised `ZeroDivisionError` on the first call. `weights=None` still means equal weights, and changing `merge.weights` after construction is checked on the next call. **Stricter:** weights that used to be silently misapplied now raise, and `weights=[]`, which used to mean equal weights, now raises too: pass `None` instead.
- `PineconeIndex.adelete()` raises when Pinecone answers a delete with an error, as the sync `delete()` does. It used to report the vectors as deleted.
- `PineconeIndex`'s async paging raises when a page fails, instead of returning an empty or partial list. `adelete()`, `aget_routes()` and a hybrid router's `aadd()` could act on that partial list. A 404 still reads as an empty index. ([#794](https://github.com/aurelio-labs/semantic-router/issues/794))
- `QdrantIndex.add()` waits for its write to land before returning, so a read straight after sees it.
- Calibration pools tied scores before fitting, so the same labelled scores give the same calibrator in any order. Output without ties is unchanged, and saved calibrators load as before. ([#788](https://github.com/aurelio-labs/semantic-router/issues/788))
- Router files are written and read as UTF-8. On Windows, saving a router with characters outside the locale's code page used to raise `UnicodeEncodeError`, and loading a file written elsewhere could misread it. A file saved on Windows by an earlier version, in a legacy encoding with non-ASCII characters, may need converting to UTF-8 before it loads.

#### Security

- The lockfile moves litellm to 1.103.1, pyasn1 to 0.6.5, and, on Python 3.11 and later, dnspython to 2.9.2 and filelock to 4.3.0, for their advisories. On Python 3.10, filelock is 4.0.12 and dnspython stays on 2.8.0: the patched releases need Python 3.11. The package's declared dependency ranges don't change.

### v1.1.2

`1.1.2` fixes bugs in five encoders, in loading encoders from router files, and in calibration. Code and files written for `1.1.1` work unchanged.

#### Fixes

- `CohereEncoder` sends at most 96 texts per request, Cohere's limit for one embed call, and returns the embeddings in input order. A router with more than 96 utterances used to fail to encode them.
- `BedrockEncoder` with a Cohere model returns one embedding per document. It used to return one per 20-word chunk, so it gave back more embeddings than documents. Each document is now sent whole, up to 96 per request. Embed v3 takes at most 2,048 characters per text, so a longer document is cut to fit following `truncate` in `model_kwargs`. `END`, the default, keeps the start; `START` keeps the end; and `NONE` raises a `ValueError` before any call. Embed v4 texts are sent uncut. ([#824](https://github.com/aurelio-labs/semantic-router/issues/824))
- `OpenAIEncoder` raises a clear `ValueError` before any call for an empty list, an empty string, or an item that isn't a string. It used to retry, then fail with `$.input is invalid`. Whitespace-only strings are still sent. ([#530](https://github.com/aurelio-labs/semantic-router/issues/530))
- `OpenAIEncoder` accepts models that tiktoken doesn't know, such as `nomic-embed-text` on an OpenAI-compatible server. It counts tokens with `cl100k_base` for them, where it used to raise `KeyError`.
- `HFEndpointEncoder` stops resending a request once it succeeds. It used to send a successful request again until its retries ran out, three times by default. When an endpoint still answers 503 after the retries, it raises a `ValueError`; it used to return the error body as embeddings.
- `GoogleEncoder` defaults to `text-embedding-005`, because Google retired the old default, `textembedding-gecko@003`. Both give 768-dimensional embeddings. `GOOGLE_EMBEDDING_MODEL` still overrides it.
- An encoder block in a router file can leave out `name`, and the encoder then uses its default model. `AutoEncoder` does the same when passed `name=None`. This used to fail validation for `FastEmbedEncoder`, `HuggingFaceEncoder`, `VitEncoder`, `CLIPEncoder`, `BedrockEncoder` and `LocalEncoder`.
- `fit` and `afit` raise a clear `ValueError` when a query scores no route, as on a router with no routes. They used to fail with `max() iterable argument is empty`. ([#806](https://github.com/aurelio-labs/semantic-router/issues/806))

### v1.1.1

#### Security

- **LiteLLM 1.107.0 is excluded.** That PyPI release contained malware (a supply-chain attack, live on PyPI on 21 October 2026 from 11:39 to 13:23 UTC), and the `litellm` extra allowed it. The extra is now `litellm>=1.84.0,!=1.107.0`. PyPI has removed 1.107.0, but a private mirror may still serve it.

  If you installed `semantic-router[litellm]` or `[all]` without a lockfile in that window, check without starting Python in that environment: any Python start, `pip` included, runs the malware again. Look at your lockfile or deployment records, or search the environment from a shell, for example `find <env> -name 'litellm-1.107.0.dist-info' -o -name cook.pth -o -name sitecustomize.py`. `pip show litellm` is safe only in an environment you know is clean, such as one you've just rebuilt.

  If 1.107.0 was installed, follow [LiteLLM's incident guidance](https://docs.litellm.ai/blog/security-incident-oct-21-2026#what-to-do-if-you-are-affected): isolate the host, rebuild the environment rather than reinstalling into it, and rotate every credential it could reach, from a clean machine. Finding nothing doesn't prove the environment was never exposed.
- **certifi 2026.10.19 in the lockfile.** It removes the `emSign ECC Root CA - G3` root, which compromised eMudhra intermediate keys chain to ([advisory](https://github.com/advisories/GHSA-6q48-6c7w-9gw2)). semantic-router doesn't pin certifi, so `pip install -U certifi` updates the bundle in an existing environment; images and vendored bundles need rebuilding. Connections to Postgres or MongoDB over TLS may use your operating system's trust store or a CA bundle you configured instead of certifi: update whichever one they use.

### v1.1.0

`1.1.0` adds a MongoDB Atlas index and fixes four bugs. Code and files written for `1.0.2` work unchanged, apart from the `QdrantIndex.ais_ready()` change below.

#### Feature: MongoDB Atlas Vector Search

- `MongoDbIndex` stores routes in MongoDB and searches them with Atlas Vector Search: `pip install "semantic-router[mongodb]"`.
- The first `add` creates the collection and its vector search index, so there's nothing to set up in Atlas first. Atlas makes new records searchable a moment after they're written, so `add` waits until they are (up to `sync_timeout`, 30 seconds by default).
- Cosine and dot product scores are the raw similarity, the same scale as the other indexes. `namespace` keeps tenants apart in one collection.
- The connection string comes from `connection_uri` or `MONGO_CONNECTION_URI`, and is never written to a file. Files save the rest, so a router on it saves and loads like any other.

#### Fixes

- `BedrockEncoder` now retries a failed call (throttling, an expired session token), making up to three attempts with backoff. It used to raise on the first error.
- `PineconeIndex.aquery()` accepts a sparse vector as a dict, as `query()` does.
- `QdrantIndex.ais_ready()` falls back to the sync check for an in-memory index, so it agrees with `is_ready()`.
- `QdrantIndex.ais_ready()` now raises when the check itself fails (Qdrant unreachable), as `is_ready()` does. It used to log a warning and return `False`. **If you call it yourself, handle the exception** where you used to treat `False` as "not ready".

### v1.0.2

`1.0.2` adds a decision model that runs locally. Code and files written for `1.0.1` work unchanged.

#### Feature: GLiNER2.5-Decide, a local decision model

- `GLiNER2DecisionModel` runs fastino/GLiNER2.5-Decide in-process, so `DecisionRouter(model=GLiNER2DecisionModel(), routes=routes)` routes with no network call and no API key.
- It answers `choice`, `noul` and `score` questions like the HTTP models, batches states (`batch_size`, default 8) and runs off the event loop. It uses CUDA, then MPS, then CPU, unless you pass `device`.
- `classifier=` takes a `gliner2` classifier you loaded yourself, such as one with a fine-tuned adapter.
- It needs the `local` extra, which now includes `gliner2` (Python < 3.13, like the other torch-based models): `pip install "semantic-router[local]"`.
- Files save it as `model: {type: gliner2, name: fastino/GLiNER2.5-Decide}`, plus `device` and `batch_size` when you set them.

### v1.0.1

`1.0.1` makes the decision model a component you pass to `DecisionRouter`, the way you pass an encoder to `IndexedRouter`. It changes `DecisionRouter`'s arguments, so code and files written for `1.0.0` need a small edit.

#### Breaking: decision models are a component

- `DecisionRouter(model=TypeSafeDecisionModel(), routes=routes)` replaces `DecisionRouter(routes=routes)`. The connection settings move to the model: `api_key`, `base_url`, `timeout`, `retries` and `concurrency`, and `model` becomes the model's `name`.
- `SystemOneDecisionModel(name=..., base_url=...)` talks to any `/v1/systemone` server (Laya, Von or your own) and sends a key only if you pass one. `TypeSafeDecisionModel` is the same with TypeSafe's defaults, and reads `JEV_API_KEY`.
- Subclass `DecisionModel` and implement `aask` to route with another kind of model.
- `choice`, `noul` and `score` move to `semantic_router.decision_models`.
- Files save the model as a block, `model: {type: typesafe, name: jev-latest}`. A `1.0.0` file, which wrote `model: jev-latest`, fails to load with an error that shows the new form.

### v1.0.0

The `1.0.0` release rebuilds the routing layer. A router is now anything that scores every route; the base class turns scores into calibrated confidence, and routers compose. It's a breaking release: the [migration guide](guides/migration-to-v1) covers every change, with before and after code.

#### Feature: Router types

- `IndexedRouter` replaces `SemanticRouter`. Passing a `sparse_encoder` makes it hybrid, which replaces `HybridRouter`. The hybrid `alpha` (the weight on the dense score) defaults to 0.7, not 0.3, and now weights the dense side on `HybridLocalIndex` too.
- `DecisionRouter` routes with a decision model over TypeSafe's `/v1/systemone` API (Jev, Laya, Von), and `aask()` answers several `choice`, `noul` and `score` questions about one message in a single call.
- `Chain` falls through from a fast router to a slower one when the fast one isn't confident. `Merge` takes a weighted average of several routers.
- Subclass `BaseRouter` and implement one async method, `_scores`, to build your own router.
- `DecisionRouter(concurrency=8)` sets how many requests a batch keeps in flight.

#### Feature: Calibration

- `fit()` learns a map from raw score to the probability that the top route is right (Platt or isotonic), and returns a `FitReport` with accuracy and calibration error. It replaces the random threshold search.
- `confidence_threshold` replaces `score_threshold`, on the router and on each route. A per-call `threshold=` overrides both.
- `RouteChoice` is now `name`, `confidence` and `calibrated`.

#### Feature: The index is the source of truth

- `router.routes` is a cached view of the index, filled on build and after the router's own `add`/`remove`. `refresh()` / `arefresh()` re-read it, and `refresh_interval` re-reads it during calls once it's that many seconds old. A query always searches the index itself.
- An `IndexedRouter` can open an index that 0.x filled: `IndexedRouter(encoder=..., index=...)` with no routes reads them back.

#### Feature: Config files

- `router.to_yaml(path=)`, `router.to_json(path=)` and `load_router(path=)` save and load any router type, keyed on `router_type`, with the calibrator and without secrets.

#### Removed

- Index sync: `auto_sync`, `sync()`, `is_synced()`, `get_utterance_diff()`, and the hash, lock and config records. The index is the single source of truth.
- Dynamic routes and the `semantic_router.llms` package, `function_schemas`, `RouteChoice.function_call` and `similarity_score`.
- `route_filter`, `vector=` and `simulate_static=` on router calls.
- The default `OpenAIEncoder()`: the encoder is now required.
- `score_threshold` on encoders, and `llama-cpp-python` from the `[local]` extra.
- Default thresholds: with no `confidence_threshold`, the best route always wins.

---

### v0.1.12

The `0.1.12` release brings Pinecone v7 support and AWS Bedrock boto3 client integration, improving compatibility and expanding cloud deployment options.

#### Feature: Pinecone v7 Upgrade

Semantic Router now supports Pinecone Python SDK v7, providing:
- Improved data plane performance and reliability
- Enhanced async support for high-throughput applications
- Simplified API structure for better developer experience
- Better error handling and retry logic

The upgrade is backward compatible - existing code continues to work without changes. For shared index deployments, set `PINECONE_INDEX_NAME` to reuse existing indexes and avoid quota limits. Semantic Router automatically isolates data using namespaces.

#### Feature: Bedrock boto3 Client Support

Added support for custom boto3 clients in the `BedrockEncoder`, enabling:
- Advanced AWS credential management (IAM roles, cross-account access)
- Custom retry policies and timeout configurations
- VPC endpoint support for private deployments
- Better integration with existing AWS infrastructure

This provides greater flexibility for enterprise AWS deployments while maintaining backward compatibility with the existing credential-based approach.

#### Chore: Relaxed OpenAI SDK Dependency

Updated OpenAI SDK dependency constraints from `<2.0.0` to `<3.0.0`, allowing compatibility with OpenAI SDK v2.x releases. This provides access to newer OpenAI features and improvements while maintaining stability through the v2 major version.

---

### v0.1.11

The `0.1.11` release introduces new encoder options for local and self-hosted deployments, alongside sparse encoding improvements and CI/CD enhancements.

#### Feature: Local Encoder

Added `LocalEncoder` for fully local embedding generation using sentence-transformers:
- No API keys or internet connection required
- Automatic device selection (CUDA, MPS, CPU)
- Support for any sentence-transformers model
- Privacy-first design - all data stays on your machine

Perfect for offline deployments, privacy-sensitive applications, or development environments.

#### Feature: Local Sparse Encoder 

Added sparse encoder support using sentence transformers with `LocalSparseEncoder`.
- Same offline advantages as the Local Encoder above.
- Better handling of sentence boundaries
- Improved BM25 and TF-IDF implementations
- Enhanced compatibility with `HybridRouter`
#### Feature: Ollama Encoder

Introduced `OllamaEncoder` for using Ollama-hosted embedding models:
- Works with any Ollama embedding model (nomic-embed-text, mxbai-embed-large, etc.)
- Full control over model versions and hosting
- Low latency with local Ollama instances
- Both sync and async support

Ideal for organizations wanting to self-host embedding models while maintaining API-like convenience.


#### Feature: Dagger CI

Implemented Dagger for CI/CD pipeline, providing:
- Faster, more reliable builds
- Better caching and parallelization
- Consistent local and remote execution
- Improved developer experience

#### Chore: Torch Dependency Optimization

Removed torch from main dependencies to reduce installation size. PyTorch is now only installed when needed via `semantic-router[local]` extras, reducing default installation from ~2GB to <100MB.

---

### v0.1.10

The `0.1.10` release was primarily focused on expanding async support for `QdrantIndex`, `PostgresIndex`, and `HybridRouter`, alongside many synchronization and testing improvements.

#### Feature: Expanded Async Support

- **QdrantIndex**: Async methods have been brought inline with our other indexes, ensuring consistent behavior.
- **PostgresIndex**: Async methods have been added to the `PostgresIndex` for improved performance in async environments.
- **HybridRouter**: Async support for the `HybridRouter` is now aligned with the `SemanticRouter`, providing a more consistent experience.

#### Fixes and Optimizations

- **LocalIndex Bug Fix**: Added a `metadata` attribute to the local index. This fixes a bug where `LocalIndex` embeddings would always be recomputed, as reported in [issue #585](https://github.com/aurelio-labs/semantic-router/issues/585).
- Various other bug fixes and optimizations have been included in this release.
- The `urllib3` library has been upgraded.
- Test compatibility and synchronization have been optimized.

---

### v0.1.9

The `0.1.9` update focuses on improving support for our local deployment options. We have standardized the `PostgresIndex` to bring it in line with other index options and prepare it for future feature releases. For `local` extras (including `transformers` and `llama_cpp` support) and `postgres` extras we have resolved issues making those extras unusable with Python 3.13.

Continue reading below for more detail.

#### Feature: Improvements to `postgres` Support

- **Upgrade from psycopg2 to v3 (psycopg)**: We've upgraded our PostgreSQL driver from psycopg2 to the newer psycopg v3, which provides better performance and modern Python compatibility.

- **Standardization of sync methods**: The `PostgresIndex` class now has standardized synchronous methods that integrate seamlessly into our standard pytest test suite, ensuring better testing coverage and reliability.

- **Addition of IndexType support**: We've introduced `IndexType` which includes `FLAT`, `IVFFLAT`, and `HNSW` index types. Both `FLAT` and `IVFFLAT` map to the `IVFFLAT` index in pgvector (pgvector does not currently support `FLAT` and so `IVFFLAT` is the closest approximation - but our other indexes do). `FLAT` is now the default index type. We recommend `HNSW` for high-scale use cases with many millions of utterances due to its higher memory requirements and complexity.

#### Feature: Configurable Logging

- **Environment variable log level control**: Logger now supports configurable log levels via environment variables. Set `SEMANTIC_ROUTER_LOG_LEVEL` or `LOG_LEVEL` to control logging verbosity (e.g., `DEBUG`, `INFO`, `WARNING`, `ERROR`). Defaults to `INFO` if not specified.

#### Fix: Local Installation for Python 3.13 and up

Python 3.13 and up had originally been incompatible with our local installations due to the lack of compatability with PyTorch and the (then) new version of Python. We have now added the following version support for `local` libraries:

```python
local = [
    "torch>=2.6.0 ; python_version >= '3.13'",
    "transformers>=4.50.0 ; python_version >= '3.13'",
    "tokenizer>=0.20.2 ; python_version >= '3.13'",
    "llama-cpp-python>=0.3.0 ; python_version >= '3.13'",
]
```

#### Fix: Consistent Index Length Behavior

- **Standardized `__len__` method across all index implementations**: All index types now consistently return `0` when uninitialized, preventing potential `AttributeError` exceptions that could occur in `PineconeIndex` and `QdrantIndex` when checking the length of uninitialized indexes.

#### Chore: Broader and More Useful Tests

We have broken our tests apart into strict unit and integration test directories. Now, when incoming PRs are raised we will no longer trigger integration tests that require API keys to successfully run. To ensure we're still covering all components of the library we have broadened our testing suite to extensively test `LocalIndex`, `PineconeIndex` (via Pinecone Local), `PostgresIndex`, and `QdrantIndex` within those unit tests.
