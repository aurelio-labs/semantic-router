---
title: Routing between LLMs
description: Does picking an LLM per question beat always calling the same one? What we measured, and where it stops working.
---

You can use Semantic Router to choose which LLM answers each question: one route per kind of task, and a model for each route. On [LLMRouterBench](https://huggingface.co/datasets/NPULH/LLMRouterBench), with a route for each kind of task, it scored 1.4 points higher than always using Gemini 2.5 Pro, the best-scoring single model, at 41% lower cost.

That only holds when your routes match your traffic. When we left a benchmark out of the router's examples and tuning, the best-quality setting had no clear gain, averaged over questions, over picking at random with the same mix of models.

## Results

6,031 held-out questions from ten benchmarks, covering maths, coding, science, trivia, agents and open-ended requests. Scores and costs are averages over questions, and the router's cost includes its embeddings.

| | Score (95% interval) | Cost per 1,000 questions |
|---|---|---|
| **Router, best quality** | **61.6%** (60.3–62.9) | **$35.31** |
| **Router, money saver** | **60.7%** (59.5–62.0) | **$25.79** |
| Always Gemini 2.5 Pro | 60.2% (58.9–61.4) | $59.59 |
| Random, same mix as best quality | 59.5% (58.3–60.6) | $43.24 |
| Always GPT-5 | 59.1% (57.7–60.3) | $31.91 |
| Random, same mix as money saver | 57.6% (56.5–58.7) | $22.18 |
| Always Qwen3-235B | 54.9% (53.7–56.2) | $1.34 |
| Best possible pick for every question | 75.9% (74.8–77.0) | $11.53 |

The two router rows use the same routes with different models behind them. **Best quality** aims for the highest score at no more than Gemini 2.5 Pro's cost. **Money saver** aims for the lowest cost at no less than its score.

- **The routing itself helps.** Best quality beats a random pick with the same mix of models by 2.1 points (1.5 to 2.7).
- **No setting beats every single model on both score and cost.** Best quality scores 2.6 points higher than GPT-5 but costs 11% more. Money saver beats GPT-5 on both, but its 0.5-point lead over Gemini 2.5 Pro is too small to be sure of.
- **There's a lot of room left.** Always knowing the best of the three models would score 75.9%.

## When no route fits

We also left out one benchmark at a time, so the router's examples, calibration and settings never used its questions. For eight of the ten, that removed the only route for that kind of task.

The three models are shared across these runs. We chose them, and the default model, once, using tuning questions from every benchmark, including the one left out. So this tests new questions for the router, not a fresh choice of models. Leaving SimpleQA out of that choice, for example, would have changed both the cheap model and the default.

| | Score | Cost per 1,000 questions |
|---|---|---|
| Best quality, benchmark left out | 60.0% | $42.60 |
| Random, same mix as best quality | 59.6% | $44.94 |
| Money saver, benchmark left out | 59.4% | $32.30 |
| Random, same mix as money saver | 58.6% | $31.19 |
| Always Gemini 2.5 Pro | 60.2% | $59.59 |
| Always GPT-5 | 59.1% | $31.91 |

- **Best quality:** its 0.4-point lead over random is within the noise (-0.2 to 1.0).
- **Money saver:** its 0.8-point lead over random is small but clear (0.2 to 1.4). It still scores below Gemini 2.5 Pro.
- **Counting every benchmark equally, this swaps:** best quality leads random by a clear 1.7 points (0.9 to 2.6), and money saver's 0.7-point lead is within the noise (-0.5 to 1.7).

Add a route for each kind of task you expect, and [fit](../features/calibration) on real queries.

## Set it up

Give each kind of task a route, then map routes to models. Set a threshold, so a question that fits no route goes to your best all-round model.

```python
from semantic_router import IndexedRouter, Route
from semantic_router.encoders import OpenAIEncoder

routes = [
    Route(name="coding", utterances=["write a function that merges two sorted lists", "why does this loop never end?", "solve this in O(n log n)"]),
    Route(name="trivia", utterances=["who won the 1998 world cup?", "what year was the telephone patented?", "which river runs through Vienna?"]),
]
router = IndexedRouter(
    encoder=OpenAIEncoder(name="text-embedding-3-small"),
    routes=routes,
    confidence_threshold=0.5,
)
# X: real questions the router hasn't seen. y: the route each one belongs to, or None
router.fit(X=X, y=y)

models = {"coding": "gpt-5", "trivia": "gemini-2.5-pro"}

choice = router("reverse a linked list in place")
model = models.get(choice.name, "gemini-2.5-pro")
```

Three utterances per route keep the example short; the benchmark used up to 25. To choose the models, score each one on a sample of your own questions and compare them route by route.

## How we measured it

- **No LLM was called.** The dataset already holds each model's recorded answers, scores and costs from 2025. We replayed them, so today's models and prices will give different numbers.
- **Split by question:** 20% for example utterances, 30% for calibration and choosing models, 50% for the test. The routes, thresholds and model choices were fixed before any test question was scored.
- **Router:** Semantic Router 1.6.0, an `IndexedRouter` with OpenAI `text-embedding-3-small`.
- **Routes follow the dataset's own task types,** so the main result is a best case.
- **Three benchmarks make up 77% of the questions:** SimpleQA, MMLU-Pro and Humanity's Last Exam. Counting every benchmark equally, best quality scores 68.8%, against 66.5% for GPT-5 and 63.6% for Gemini 2.5 Pro. GPT-5 is then the best single model, and best quality costs 21% more than it does.
- **It never fell back to a default model.** Calibration chose a threshold of 0 for both settings.
- **Failed calls:** we dropped the 202 questions where any model's call failed.

On a second dataset, [RouterBench](https://huggingface.co/datasets/withmartian/routerbench), the gain was tiny: 0.1 points higher than always using GPT-4 for 1.2% less, because 98.7% of questions went to GPT-4 anyway.

## Why compare with a single model?

A router can look good just by sending most questions to a good model. [Kumar and Saminathan (2026)](https://arxiv.org/abs/2608.14641) tested four open-source routers on four benchmarks and found that the gains followed which models were picked more than how well tasks were matched to them. Semantic Router 0.1.15 scored the same as always using the mid-priced model on three benchmarks, and within 0.003 on the fourth. In their setup, with three example utterances per route and no tuning, it fell back to that model 91% of the time.

They recommend reporting the score of always using one model, and the mix of models a router picks. That's why the tables above include single models, and a random pick with the same mix as the router.

## Run it yourself

```bash
uv run --with "pandas<3" python benchmarks/model_routing_data.py  # downloads the datasets, about 1.4 GB
uv run python benchmarks/model_routing_embed.py                   # needs OPENAI_API_KEY, about $0.19
uv run python benchmarks/model_routing.py test
```

The script is [`benchmarks/model_routing.py`](https://github.com/aurelio-labs/semantic-router/blob/main/benchmarks/model_routing.py), and the raw results are in [`benchmarks/results/model_routing.json`](https://github.com/aurelio-labs/semantic-router/blob/main/benchmarks/results/model_routing.json).
