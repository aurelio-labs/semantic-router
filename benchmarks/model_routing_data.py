"""data for model_routing.py: which of several llms should answer each question?

usage: uv run --with "pandas<3" python benchmarks/model_routing_data.py

two public datasets that already hold every model's score and cost for every question, so no
llm is called. both are downloaded once into benchmarks/.cache/ (gitignored), checked against a
sha256, and boiled down to one json per dataset:
- LLMRouterBench (NPULH/LLMRouterBench, MIT; source questions keep their own licences)
- RouterBench 0-shot (withmartian/routerbench; the dataset page states no licence, so only
  totals are ever published)

the split is decided by a hash of the question's text alone, so a repeated question can never
sit on both sides: 20% examples (route utterances), 30% calib, 50% test.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import subprocess
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

CACHE = Path(__file__).parent / ".cache" / "model_routing"
HF = "https://huggingface.co/datasets"
SOURCES = {
    "llmrouterbench.tar.gz": (
        "b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1",
        [
            f"{HF}/NPULH/LLMRouterBench/resolve/b95870f9e60c589e82f7972c91ffa8de9ca89f85/bench-release.tar.gz",
            # the authors' own mirror, linked from their README
            "https://drive.usercontent.google.com/download?id=12pupoZDjqziZ2JPspH60MCC8fdXWgnX1&export=download&confirm=t",
        ],
    ),
    "routerbench_0shot.pkl": (
        "ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d",
        [f"{HF}/withmartian/routerbench/resolve/main/routerbench_0shot.pkl"],
    ),
}
# LLMRouterBench's own performance-cost setting: these benchmarks and splits, and $ per 1M
# tokens (input, output). gpt-5-chat and qwen3-235b-thinking miss a benchmark, so are left out
BENCHMARKS = {
    "aime": "math",
    "livemathbench": "math",
    "livecodebench": "coding puzzle",
    "swe-bench": "repository bug fix",
    "gpqa": "graduate science",
    "hle": "expert exam",
    "mmlupro": "general exam",
    "simpleqa": "factual trivia",
    "tau2": "customer service agent",
    "arenahard": "open-ended request",
}
SPLITS = {"test", "hybrid", "v1", "test_3000", "verified"}
PRICES = {
    "claude-sonnet-4": (3.00, 15.00),
    "deepseek-r1-0528": (0.50, 2.15),
    "deepseek-v3-0324": (0.25, 0.88),
    "deepseek-v3.1-terminus": (0.27, 1.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "glm-4.6": (0.60, 2.20),
    "gpt-5": (1.25, 10.00),
    "intern-s1": (0.18, 0.54),
    "kimi-k2-0905": (0.50, 2.00),
    "qwen3-235b-a22b-2507": (0.09, 0.60),
}
MIN_KIND = 200  # RouterBench: a source with fewer questions gets no route of its own


def digest(text: str) -> int:
    return int(hashlib.sha256(text.strip().encode()).hexdigest(), 16)


def split_of(text: str) -> str:
    h = digest(text)
    if h % 2:
        return "test"
    return "examples" if (h // 2) % 5 < 2 else "calib"


def fetch(name: str) -> Path:
    want, urls = SOURCES[name]
    path = CACHE / name
    for url in [None, *urls]:
        if url:
            print(f"downloading {name}")
            subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", path, url])
        if path.exists():
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() == want:
                    return path
    raise SystemExit(f"{name}: no source gave a file with sha256 {want}")


def llmrouterbench() -> list[dict]:
    rows: dict[tuple[str, str], dict] = {}
    unmeasured: Counter[str] = Counter()
    priced: Counter[str] = Counter()
    # streamed, never extracted
    with tarfile.open(fetch("llmrouterbench.tar.gz"), "r|gz") as tar:
        for m in tar:
            p = m.name.split("/")
            if not m.name.endswith(".json") or p[-1].startswith("._") or len(p) < 4:
                continue
            bench, model = p[1], p[-2]
            # arenahard has no split folder
            split = p[2] if len(p) == 5 else None
            if bench not in BENCHMARKS or model not in PRICES:
                continue
            if split is not None and split not in SPLITS:
                continue
            f = tar.extractfile(m)
            assert f is not None
            for r in json.loads(f.read())["records"]:
                row = rows.setdefault(
                    (bench, str(r["index"])),
                    {
                        "bench": bench,
                        "kind": BENCHMARKS[bench],
                        "text": str(r["origin_query"]).strip(),
                        "score": {},
                        "cost": {},
                        "failed": [],
                    },
                )
                assert model not in row["score"], (bench, r["index"], model)
                cost = float(r["cost"] or 0)
                if not cost and (r["completion_tokens"] or 0) > 0:
                    # an answer whose cost was not recorded: price its tokens
                    i, o = PRICES[model]
                    cost = (r["prompt_tokens"] * i + r["completion_tokens"] * o) / 1e6
                    priced[model] += 1
                elif not cost:
                    # no tokens and no cost: the call failed, so the score says nothing
                    row["failed"].append(model)
                    unmeasured[model] += 1
                row["score"][model] = float(r["score"] or 0)
                row["cost"][model] = cost
    missing = BENCHMARKS.keys() - {r["bench"] for r in rows.values()}
    assert not missing, missing
    print("cost filled in from tokens:", dict(priced))
    print("failed calls:", dict(unmeasured))
    return list(rows.values())


class FrameOnly(pickle.Unpickler):
    """a pickle can run code. this one may only build a pandas frame."""

    ALLOWED = {
        ("builtins", "slice"),
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.numeric", "_frombuffer"),
        ("pandas._libs.internals", "_unpickle_block"),
        ("pandas.core.frame", "DataFrame"),
        ("pandas.core.indexes.base", "Index"),
        ("pandas.core.indexes.base", "_new_Index"),
        ("pandas.core.indexes.range", "RangeIndex"),
        ("pandas.core.internals.managers", "BlockManager"),
    }

    def find_class(self, module: str, name: str):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        return super().find_class(module, name)


def routerbench() -> list[dict]:
    with fetch("routerbench_0shot.pkl").open("rb") as f:
        df = FrameOnly(f).load()
    models = [c for c in df.columns if f"{c}|total_cost" in df.columns]

    def source(name: str) -> str:
        for prefix in ("mmlu", "chinese"):
            if name.lower().startswith(prefix):
                return prefix
        return name

    df["bench"] = df.eval_name.map(source)
    sizes = df.bench.value_counts()
    return [
        {
            "bench": r["bench"],
            "kind": r["bench"] if sizes[r["bench"]] >= MIN_KIND else None,
            # the column holds a python list printed as text
            "text": str(r["prompt"]).strip(),
            "score": {m: float(r[m]) for m in models},
            "cost": {m: float(r[f"{m}|total_cost"]) for m in models},
            "failed": [],
        }
        for r in df.to_dict("records")
    ]


def load(name: str) -> list[dict]:
    path = CACHE / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"no {path}: run benchmarks/model_routing_data.py first")
    return json.loads(path.read_text())


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, build in (
        ("llmrouterbench", llmrouterbench),
        ("routerbench", routerbench),
    ):
        rows = build()
        models = set(rows[0]["score"])
        assert all(set(r["score"]) == models for r in rows), "a model misses a question"
        for r in rows:
            r["split"] = split_of(r["text"])
        (CACHE / f"{name}.json").write_text(json.dumps(rows))
        counts: dict[str, Counter] = defaultdict(Counter)
        for r in rows:
            counts[r["bench"]][r["split"]] += 1
        print(f"{name}: {len(rows)} questions, {len(models)} models")
        for bench, c in sorted(counts.items()):
            print(
                f"  {bench:28}"
                + "  ".join(f"{s} {c[s]:5}" for s in ("examples", "calib", "test"))
            )


if __name__ == "__main__":
    main()
