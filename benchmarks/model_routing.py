"""does routing each question to one of three llms beat always calling one of them?

usage: uv run --with "pandas<3" python benchmarks/model_routing_data.py    # once, downloads
       uv run python benchmarks/model_routing_embed.py                     # once, about $0.19
       uv run python benchmarks/model_routing.py tune    # writes results/model_routing_setup.json
       uv run python benchmarks/model_routing.py test    # scores the test half with that setup

replay, so no llm is called: both datasets already hold every model's score and cost.

everything is chosen on the tuning half (examples + calib). `test` refuses to run unless this
code and the setup file are committed, and it stops if it can't rebuild the same setup.

- tiers: the best scorer in each of three cost bands. the reference is the best of the three.
- router: IndexedRouter, one route per kind of task, up to 25 example questions each, fitted on
  calib. top_k and aggregation are the pair that finds the right route most often on calib. each route maps to a tier; under the threshold, the reference.
- quality policy: the best score on calib for no more than the reference costs.
  saver policy: the lowest cost on calib that still scores at least what the reference does.
- seen run: every benchmark has examples. unseen run: each benchmark's questions are answered by
  a router whose examples, calibration and policy never saw that benchmark. it is a holdout with
  a shared model pool: the tiers and the reference are chosen once, on every benchmark's tuning
  questions, the left-out one's too.

the headline averages over questions; the average over benchmarks is reported beside it. the
router pays for embedding each question. a question where any model's call failed is dropped for
every model (the `as published` rows keep it, as a zero that cost nothing).

a policy wins if, at a confidence level corrected for all 8 tests in a dataset (2 runs x 2
policies x 2 rules), it is either
  better:  a higher score than the reference for no more money, or
  cheaper: within MARGIN of its score, for less money;
and it beats a router that picks at random with the same mix of models; and no single model of
the whole pool, on the test half, scores at least as much for no more money.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sqlite3
import subprocess
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

import numpy as np
from model_routing_data import load
from model_routing_embed import DB, PRICE, key

from semantic_router.encoders import DenseEncoder
from semantic_router.route import Route
from semantic_router.routers import IndexedRouter

RESULTS = Path(__file__).parent / "results"
SETUP = RESULTS / "model_routing_setup.json"
OUT = RESULTS / "model_routing.json"
# upper edges of the cheap and mid bands, $ per 1,000 questions
BANDS = {"llmrouterbench": (10, 50), "routerbench": (0.15, 1.5)}
N_EXAMPLES = 25
TOP_KS = (5, 10, 20)
Aggregation = Literal["mean", "max", "sum"]
AGGREGATIONS: tuple[Aggregation, ...] = ("mean", "max", "sum")
THRESHOLDS = [
    0.0,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.95,
    1.01,
]  # 1.01: always fall back
LAMBDAS = [0.0, *np.logspace(-2, 2.5, 19).tolist()]  # score given up per $ saved
MARGIN = 0.01
DRAWS, SEED = 10_000, 0
TESTS = 8
LEVELS = {"95": 0.05, "corrected": 0.05 / TESTS}
POLICIES = ("quality", "saver")

VECS: dict[str, np.ndarray] = {}


class CachedEncoder(DenseEncoder):
    """text-embedding-3-small, read from the cache model_routing_embed.py wrote."""

    name: str = "text-embedding-3-small"
    type: str = "cached"

    def __call__(self, docs: list[str]) -> list[list[float]]:
        return [VECS[d] for d in docs]  # type: ignore[misc]

    async def acall(self, docs: list[str]) -> list[list[float]]:
        return self(docs)


class Data:
    """a dataset as arrays: one row per question, one column per model."""

    def __init__(self, name: str, splits: set[str]):
        rows = [r for r in load(name) if r["split"] in splits]
        self.models = sorted(rows[0]["score"])
        self.text = np.array([r["text"] for r in rows], dtype=object)
        self.kind = np.array([r["kind"] for r in rows], dtype=object)
        self.bench = np.array([r["bench"] for r in rows])
        self.split = np.array([r["split"] for r in rows])
        self.failed = np.array([bool(r["failed"]) for r in rows])
        self.failures = {m: sum(m in r["failed"] for r in rows) for m in self.models}
        self.score = np.array([[r["score"][m] for m in self.models] for r in rows])
        self.cost = np.array([[r["cost"][m] for m in self.models] for r in rows])
        db = sqlite3.connect(DB)
        tokens = {}
        for t in set(self.text):
            hit = db.execute(
                "select tokens, vec from vecs where key = ?", (key(t),)
            ).fetchone()
            if hit is None:
                raise SystemExit(
                    "embeddings missing: run benchmarks/model_routing_embed.py"
                )
            tokens[t], VECS[t] = hit[0], np.frombuffer(hit[1], np.float32)
        self.embed = np.array([tokens[t] * PRICE for t in self.text])


def tiers(d: Data, name: str) -> tuple[list[int], int]:
    """the best scorer in each cost band, and the best of the three (the reference)."""
    ok = ~d.failed
    score, cost = d.score[ok].mean(0), d.cost[ok].mean(0) * 1000
    band = np.digitize(cost, BANDS[name])
    picks = [
        int(max(np.flatnonzero(band == b), key=lambda m: score[m])) for b in range(3)
    ]
    return picks, int(np.argmax(score[picks]))


def search(
    routes: list[Route], texts: np.ndarray, kinds: np.ndarray
) -> tuple[int, Aggregation]:
    """the top_k and aggregation that put the most of these questions on their own route."""
    of = np.array([i for i, r in enumerate(routes) for _ in r.utterances])
    names = np.array([r.name for r in routes], dtype=object)
    stored = np.stack([VECS[u] for r in routes for u in r.utterances])
    sims = np.stack([VECS[t] for t in texts]) @ stored.T
    order = np.argsort(-sims, axis=1)
    best = (-1.0, TOP_KS[0], AGGREGATIONS[0])
    for k in TOP_KS:
        top = order[:, :k]
        sim = np.take_along_axis(sims, top, 1)[:, :, None]
        hit = of[top][:, :, None] == np.arange(len(routes))
        total, n = (sim * hit).sum(1), hit.sum(1)
        scores: dict[Aggregation, np.ndarray] = {
            "mean": total / np.maximum(n, 1),
            "max": np.where(hit, sim, -np.inf).max(1),
            "sum": total,
        }
        for how, score in scores.items():
            right = names[np.where(n > 0, score, -np.inf).argmax(1)] == kinds
            if right.mean() > best[0]:
                best = (float(right.mean()), k, how)
    return best[1], best[2]


def build(d: Data, without: str | None) -> tuple[IndexedRouter, np.ndarray, dict]:
    """a router that never saw benchmark `without`, and the calib rows it may use."""
    seen = d.bench != without
    routes = []
    for kind in sorted({k for k in d.kind[seen] if k}):
        pool = set(d.text[seen & (d.kind == kind) & (d.split == "examples")])
        # a salted hash picks the examples: random, but the same every time
        pick = sorted(
            pool, key=lambda t: hashlib.sha256(f"example {t}".encode()).digest()
        )
        if pick:
            routes.append(Route(name=kind, utterances=pick[:N_EXAMPLES]))
    calib = np.flatnonzero(seen & (d.split == "calib") & ~d.failed)
    top_k, aggregation = search(routes, d.text[calib], d.kind[calib])
    router = IndexedRouter(
        encoder=CachedEncoder(), routes=routes, top_k=top_k, aggregation=aggregation
    )
    router.fit(X=list(d.text[calib]), y=list(d.kind[calib]))
    return router, calib, {"top_k": top_k, "aggregation": aggregation}


def ask(router: IndexedRouter, texts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """the top route and its confidence, before any threshold."""

    async def go():
        return [await router.acall(t, threshold=0.0) for t in texts]

    picks = asyncio.run(go())
    return np.array([p.name for p in picks], dtype=object), np.array(
        [p.confidence for p in picks]
    )


def choose(names: np.ndarray, conf: np.ndarray, policy: dict, ref: int) -> np.ndarray:
    to = np.array([policy["models"].get(n, ref) for n in names])
    return np.where(conf >= policy["threshold"], to, ref)


def tune_policies(
    names: np.ndarray,
    conf: np.ndarray,
    score: np.ndarray,
    cost: np.ndarray,
    embed: np.ndarray,
    ref: int,
) -> dict[str, dict]:
    rows = np.arange(len(names))
    base_score, base_cost = score[:, ref].mean(), cost[:, ref].mean()
    found = []
    for lam in LAMBDAS:
        value = score - lam * cost
        models = {
            str(n): int(value[names == n].mean(0).argmax()) for n in sorted(set(names))
        }
        for thr in THRESHOLDS:
            policy = {"threshold": thr, "models": models}
            pick = choose(names, conf, policy, ref)
            found.append(
                (score[rows, pick].mean(), (cost[rows, pick] + embed).mean(), policy)
            )
    never = {
        "threshold": 1.01,
        "models": {},
    }  # nothing better on calib: always the reference
    quality = [f for f in found if f[1] <= base_cost]
    saver = [f for f in found if f[0] >= base_score]
    return {
        "quality": max(quality, key=lambda f: (f[0], -f[1]))[2] if quality else never,
        "saver": min(saver, key=lambda f: (f[1], -f[0]))[2] if saver else never,
    }


def make_setup(name: str, d: Data) -> tuple[dict, dict]:
    """every choice, from the tuning half alone. also returns the routers, ready to ask."""
    tune = d.split != "test"
    t = Data.__new__(Data)
    t.models = d.models
    for f in ("text", "kind", "bench", "split", "failed", "score", "cost", "embed"):
        setattr(t, f, getattr(d, f)[tune])
    picks, ref = tiers(t, name)
    runs, routers = {}, {}
    for without in [None, *sorted(set(t.bench))]:
        router, calib, found = build(t, without)
        assert router.calibrator is not None
        names, conf = ask(router, t.text[calib])
        runs[str(without)] = {
            **found,
            "calibrator": {
                k: [round(x, 6) for x in v] for k, v in router.calibrator.params.items()
            },
            "right_route": round(float((names == t.kind[calib]).mean()), 4),
            **tune_policies(
                names,
                conf,
                t.score[calib][:, picks],
                t.cost[calib][:, picks],
                t.embed[calib],
                ref,
            ),
        }
        routers[str(without)] = router
    return {
        "tiers": [d.models[m] for m in picks],
        "reference": d.models[picks[ref]],
        "runs": runs,
    }, routers


def answer(
    d: Data, setup: dict, routers: dict, run: str
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """for each policy, the tier picked for every row of d and whether it was a fallback."""
    ref = setup["tiers"].index(setup["reference"])
    out = {
        p: (np.full(len(d.text), ref), np.zeros(len(d.text), bool)) for p in POLICIES
    }
    for without in [None] if run == "seen" else sorted(set(d.bench)):
        rows = (
            np.arange(len(d.text))
            if without is None
            else np.flatnonzero(d.bench == without)
        )
        # a benchmark with no tuning questions was never seen by the full router either
        k = str(without) if str(without) in routers else "None"
        names, conf = ask(routers[k], d.text[rows])
        for p in POLICIES:
            policy = setup["runs"][k][p]
            out[p][0][rows] = choose(names, conf, policy, ref)
            out[p][1][rows] = conf < policy["threshold"]
            # the shipped path, with the threshold on the router, must agree
            routers[k].confidence_threshold = policy["threshold"]
            for i in range(0, len(rows), max(1, len(rows) // 20)):
                assert (routers[k](d.text[rows[i]]).name is None) == out[p][1][rows[i]]
            routers[k].confidence_threshold = None
    return out


def interval(draws: np.ndarray) -> dict[str, list[float]]:
    return {
        n: np.quantile(draws, [a / 2, 1 - a / 2]).round(6).tolist()
        for n, a in LEVELS.items()
    }


def measure(d: Data, setup: dict, picked: dict, average: str) -> dict:
    """scores, costs and paired bootstrap intervals over d's rows."""
    tier = [d.models.index(m) for m in setup["tiers"]]
    ref = d.models.index(setup["reference"])
    n, rows = len(d.text), np.arange(len(d.text))
    s, c = d.score[:, tier], d.cost[:, tier]
    # columns: every single model, the oracle, then per policy the router and its model shares
    best = np.lexsort((c, -s), axis=1)[:, 0]
    cols = {
        f"always {m}": (d.score[:, i], d.cost[:, i]) for i, m in enumerate(d.models)
    }
    cols["best possible pick"] = (s[rows, best], c[rows, best])
    share = {}
    for p, (pick, _) in picked.items():
        cols[p] = (s[rows, pick], c[rows, pick] + d.embed)
        share[p] = np.eye(3)[pick]
    X = np.column_stack([*(np.column_stack(v) for v in cols.values()), *share.values()])
    at = {k: 2 * i for i, k in enumerate(cols)}
    mix = {p: 2 * len(cols) + 3 * i for i, p in enumerate(share)}

    # resample distinct questions, so a repeated question moves as one
    _, group = np.unique(d.text.astype(str), return_inverse=True)
    G = group.max() + 1
    parts = (
        [np.ones(n, bool)]
        if average == "questions"
        else [d.bench == b for b in sorted(set(d.bench))]
    )
    sums = [np.zeros((G, X.shape[1] + 1)) for _ in parts]
    for part, total in zip(parts, sums):
        np.add.at(total, group[part], np.column_stack([X[part], np.ones(part.sum())]))

    def means(w: np.ndarray) -> np.ndarray:
        # mean of each column per part, then over the parts. a benchmark no draw hit is skipped
        out = []
        for total in sums:
            t = w @ total
            with np.errstate(invalid="ignore"):
                out.append(t[:, :-1] / t[:, -1:])
        return np.nanmean(out, axis=0)

    rng = np.random.default_rng(SEED)
    point = means(np.ones((1, G)))
    draws = np.concatenate(
        [
            means(rng.multinomial(G, np.full(G, 1 / G), size=500).astype(float))
            for _ in range(DRAWS // 500)
        ]
    )

    def random_mix(m: np.ndarray, p: str) -> tuple[np.ndarray, np.ndarray]:
        w = m[:, mix[p] : mix[p] + 3]
        singles = [at[f"always {d.models[t]}"] for t in tier]
        return (w * m[:, singles]).sum(1), (w * m[:, [i + 1 for i in singles]]).sum(1)

    def cell(score, cost, score_draws, cost_draws) -> dict:
        return {
            "score": round(float(score), 5),
            "score_ci": interval(score_draws)["95"],
            "cost_per_1k": round(float(cost) * 1000, 5),
            "cost_per_1k_ci": interval(cost_draws * 1000)["95"],
        }

    out: dict = {"questions": n, "distinct": int(G), "systems": {}, "tests": {}}
    for k, i in at.items():
        out["systems"][k] = cell(
            point[0, i], point[0, i + 1], draws[:, i], draws[:, i + 1]
        )
    for p, (_, fell) in picked.items():
        i = at[p]
        ms, mc = random_mix(point, p)
        ds, dc = random_mix(draws, p)
        out["systems"][p].update(
            # weighted like the scores: over questions, or over benchmarks
            fallback=round(float(np.mean([fell[part].mean() for part in parts])), 4),
            mix={
                m: round(float(point[0, mix[p] + j]), 4)
                for j, m in enumerate(setup["tiers"])
            },
        )
        out["systems"][f"random, same mix as {p}"] = cell(ms[0], mc[0], ds, dc)
        gain: dict[str, Any] = {
            "score": round(float(point[0, i] - ms[0]), 5),
            "score_ci": interval(draws[:, i] - ds),
        }
        against: dict[str, dict[str, Any]] = {}
        for m in d.models:
            j = at[f"always {m}"]
            diff = point[0, i : i + 2] - point[0, j : j + 2]
            dd = draws[:, i : i + 2] - draws[:, j : j + 2]
            sci, cci = interval(dd[:, 0]), interval(dd[:, 1] * 1000)
            against[m] = {
                "score": round(float(diff[0]), 5),
                "score_ci": sci,
                "cost_per_1k": round(float(diff[1]) * 1000, 5),
                "cost_per_1k_ci": cci,
                "better": sci["corrected"][0] > 0 and cci["corrected"][1] <= 0,
                "cheaper": sci["corrected"][0] > -MARGIN and cci["corrected"][1] < 0,
                "matches_router_for_no_more": bool(diff[0] <= 0 and diff[1] >= 0),
            }
        r = against[d.models[ref]]
        beats_mix = gain["score_ci"]["corrected"][0] > 0
        matched = [m for m, a in against.items() if a["matches_router_for_no_more"]]
        out["tests"][p] = {
            "better": r["better"],
            "cheaper": r["cheaper"],
            "beats_random_mix": beats_mix,
            "single_models_as_good_for_no_more": matched,
            "win": (r["better"] or r["cheaper"]) and beats_mix and not matched,
            "over_random_mix": gain,
            "against": against,
        }
    return out


def evaluate(name: str, d: Data, setup: dict, routers: dict) -> dict:
    """d holds the test rows only."""
    keep = ~d.failed
    out: dict = {
        "dropped_for_a_failed_call": int((~keep).sum()),
        "failed_calls": d.failures,
    }
    for run in ("seen", "unseen"):
        picked = answer(d, setup, routers, run)

        def sub(rows: np.ndarray) -> tuple[Data, dict]:
            t = Data.__new__(Data)
            t.models = d.models
            for f in (
                "text",
                "kind",
                "bench",
                "split",
                "failed",
                "score",
                "cost",
                "embed",
            ):
                setattr(t, f, getattr(d, f)[rows])
            return t, {p: (a[rows], b[rows]) for p, (a, b) in picked.items()}

        out[run] = {
            "over questions": measure(*_args(sub(keep), setup), "questions"),
            "over benchmarks": measure(*_args(sub(keep), setup), "benchmarks"),
            "as published": measure(
                *_args(sub(np.ones(len(keep), bool)), setup), "questions"
            ),
        }
        if name == "llmrouterbench":  # RouterBench has no licence: totals only
            out[run]["by benchmark"] = {
                b: _by_benchmark(*sub(keep & (d.bench == b)), setup)
                for b in sorted(set(d.bench))
            }
    return out


def _args(sub: tuple[Data, dict], setup: dict) -> tuple[Data, dict, dict]:
    return sub[0], setup, sub[1]


def _by_benchmark(d: Data, picked: dict, setup: dict) -> dict:
    tier = [d.models.index(m) for m in setup["tiers"]]
    rows = np.arange(len(d.text))
    out: dict[str, Any] = {
        f"always {d.models[t]}": [
            round(float(d.score[:, t].mean()), 4),
            round(float(d.cost[:, t].mean()) * 1000, 4),
        ]
        for t in tier
    }
    for p, (pick, fell) in picked.items():
        to = np.array(tier)[pick]
        out[p] = [
            round(float(d.score[rows, to].mean()), 4),
            round(float((d.cost[rows, to] + d.embed).mean()) * 1000, 4),
        ]
        out[f"{p} fallback"] = round(float(fell.mean()), 4)
    return {"questions": len(d.text), **out}


def committed() -> tuple[str, str]:
    """the commits that fixed the setup and hold this code. stops if either has changed since."""
    here = Path(__file__).parent
    files = [
        here / f
        for f in ("model_routing.py", "model_routing_data.py", "model_routing_embed.py")
    ]
    git = ["git", "-C", str(here)]
    for f in [*files, SETUP]:
        subprocess.run(
            [*git, "ls-files", "--error-unmatch", str(f)],
            check=True,
            capture_output=True,
        )
    if subprocess.run(
        [*git, "diff", "--quiet", "HEAD", "--", *map(str, [*files, SETUP])]
    ).returncode:
        raise SystemExit("commit the code and the setup before scoring the test half")

    def last(*paths: Path) -> str:
        cmd = [*git, "log", "-1", "--format=%H", "--", *map(str, paths)]
        return subprocess.run(
            cmd, check=True, capture_output=True, text=True
        ).stdout.strip()

    return last(SETUP), last(*files)


def tune(name: str) -> dict:
    d = Data(name, {"examples", "calib"})
    return make_setup(name, d)[0]


def test(name: str, setup: dict) -> dict:
    d = Data(name, {"examples", "calib"})
    again, routers = make_setup(name, d)
    if json.loads(json.dumps(again)) != setup:
        raise SystemExit(
            f"{name}: this machine rebuilds a different setup from the committed one"
        )
    return evaluate(name, Data(name, {"test"}), setup, routers)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["tune", "test"])
    step = ap.parse_args().step
    names = list(BANDS)
    RESULTS.mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        if step == "tune":
            setup = dict(zip(names, pool.map(tune, names)))
            SETUP.write_text(json.dumps(setup, indent=1) + "\n")
            for name, s in setup.items():
                print(name, "tiers", s["tiers"], "reference", s["reference"])
                for run, r in s["runs"].items():
                    print(
                        f"  without {run}: top {r['top_k']} {r['aggregation']}, right route {r['right_route']}"
                    )
                    for p in POLICIES:
                        to = {k: s["tiers"][m] for k, m in r[p]["models"].items()}
                        print(
                            f"    {p:8} threshold {r[p]['threshold']} {to if run == 'None' else ''}"
                        )
            return
        setup_commit, code_commit = committed()
        setup = json.loads(SETUP.read_text())
        found = dict(zip(names, pool.map(test, names, [setup[n] for n in names])))
    spent = sqlite3.connect(DB).execute("select sum(tokens) from spend").fetchone()[0]
    result = {
        "semantic_router": version("semantic-router"),
        "setup_commit": setup_commit,
        "code_commit": code_commit,
        "embedding_spend_usd": round(spent * PRICE, 4),
        **found,
    }
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    show(result)


def show(result: dict) -> None:
    for name in BANDS:
        for run in ("seen", "unseen"):
            for view in ("over questions", "over benchmarks", "as published"):
                r = result[name][run][view]
                print(f"\n{name}, {run}, {view}: {r['questions']} questions")
                for k, v in sorted(r["systems"].items(), key=lambda x: -x[1]["score"]):
                    lo, hi = v["score_ci"]
                    extra = (
                        f"  fallback {v['fallback']:.1%} {v['mix']}"
                        if "mix" in v
                        else ""
                    )
                    print(
                        f"  {k:42}{v['score']:.4f} [{lo:.4f}, {hi:.4f}]  ${v['cost_per_1k']:8.3f}{extra}"
                    )
                for p, t in r["tests"].items():
                    print(
                        f"  {p}: "
                        + ", ".join(
                            f"{k} {v}"
                            for k, v in t.items()
                            if k not in ("against", "over_random_mix")
                        )
                    )


if __name__ == "__main__":
    main()
