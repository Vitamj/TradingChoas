"""Build the graph, evaluate retrieval and run the live demonstration."""

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from urllib.request import Request, urlopen

import numpy as np
import tiktoken
from retrieval import Retriever, url_key

ROOT = Path(__file__).resolve().parent
REVISION = "71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"
ORIGIN = f"https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/{REVISION}"
PROMPT = (
    "Answer from numbered excerpts in at most three sentences and cite their numbers. "
    "For yes/no questions, start with yes or no when the excerpts support it. "
    "If evidence is insufficient, say so."
)
BUDGETS = (320, 640, 1280)
TOP_K = 5
# Verified demonstration cases. This preference only affects the demo picker.
DEMO_CASES = {"comparison_query": 2542, "temporal_query": 2420}


def load():
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    values = []
    hashes = {}
    for filename in ("corpus.json", "MultiHopRAG.json"):
        path = data / filename
        if not path.exists() or path.stat().st_size == 0:
            print(
                f"Downloading {filename} from pinned MultiHopRAG revision", flush=True
            )
            with urlopen(f"{ORIGIN}/{filename}", timeout=90) as response:
                raw = response.read()
            json.loads(raw)
            temp = path.with_suffix(".partial")
            temp.write_bytes(raw)
            temp.replace(path)
        raw = path.read_bytes()
        hashes[filename] = hashlib.sha256(raw).hexdigest()
        values.append(json.loads(raw))
    return *values, hashes


class Context:
    def __init__(self, retriever):
        self.retriever = retriever
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def tokens(self, text):
        return self.encoding.encode(text, disallowed_special=())

    def excerpt(self, doc, passage):
        row = self.retriever.articles[doc]
        header = f"{row['title']} ({row.get('published_at', '')})\n"
        return header + self.retriever.passages[passage]

    def pack(self, scores, best, budget):
        docs, parts = [], []
        for doc in np.argsort(-scores, kind="stable")[:TOP_K]:
            if scores[doc] <= 0 or best[doc] < 0:
                break
            prefix = "\n\n" if parts else ""
            content = (
                f"{prefix}[{len(parts) + 1}] {self.excerpt(int(doc), int(best[doc]))}"
            )
            remaining = budget - len(self.tokens("".join(parts)))
            if remaining < 72:
                break
            tokens = self.tokens(content)
            if len(tokens) > remaining:
                content = self.encoding.decode(tokens[:remaining], errors="ignore")
            parts.append(content)
            docs.append(int(doc))
        context = "".join(parts)
        while parts and len(self.tokens(context)) > budget:
            chars = self.tokens(parts[-1])
            parts[-1] = self.encoding.decode(chars[:-1], errors="ignore")
            context = "".join(parts)
        return docs, context

    def prompt(self, question, context):
        return f"{PROMPT}\n\nQuestion: {question}\n\nEvidence:\n{context}"


def split(questions):
    groups = defaultdict(list)
    for i, row in enumerate(questions):
        groups[row["question_type"]].append(i)
    rng = random.Random(42)
    dev, test = [], []
    for kind in sorted(groups):
        indices = groups[kind]
        rng.shuffle(indices)
        boundary = len(indices) // 5
        dev.extend(indices[:boundary])
        test.extend(indices[boundary:])
    return sorted(dev), sorted(test)


def gold_ids(retriever, row):
    return {retriever.ids[url_key(item["url"])] for item in row["evidence_list"]}


def relevance(docs, gold):
    hits = [doc in gold for doc in docs]
    reciprocal = next((1 / rank for rank, hit in enumerate(hits, 1) if hit), 0)
    return (
        sum(hits) / len(gold),
        reciprocal,
        int(any(hits)),
        int(all(e in docs for e in gold)),
    )


def make_rankings(retriever, questions):
    for i, row in enumerate(questions):
        scores, best = retriever.lexical(row["query"])
        graph = retriever.graph_signal(row["query"], scores)
        yield scores, best, graph
        if i and i % 500 == 0:
            print(f"Scored {i}/{len(questions)} questions", flush=True)


def calibrate(rankings, dev, gold, context):
    weights = (0.05, 0.1, 0.2, 0.35, 0.55)

    def recall(weight):
        results = []
        for i in dev:
            if gold[i]:
                scores, best, signal = rankings[i]
                fused = scores + weight * scores.max() * signal
                docs, _ = context.pack(fused, best, 640)
                results.append(relevance(docs, gold[i])[0])
        return mean(results)

    weight = max(weights, key=recall)
    positives = [float(rankings[i][0].max()) for i in dev if gold[i]]
    negatives = [float(rankings[i][0].max()) for i in dev if not gold[i]]
    thresholds = sorted({0.0, *positives, *negatives})

    def balanced(threshold):
        return (
            mean(score >= threshold for score in positives)
            + mean(score < threshold for score in negatives)
        ) / 2

    return float(weight), max(thresholds, key=balanced)


def evaluate(retriever, context, questions, hashes):
    dev, test = split(questions)
    gold = [gold_ids(retriever, row) for row in questions]
    rankings = list(make_rankings(retriever, questions))
    weight, threshold = calibrate(rankings, dev, gold, context)
    examples = {}
    results = []
    for method, graph_weight in (("Vector RAG", 0), ("GraphRAG", weight)):
        for budget in BUDGETS:
            by_kind = defaultdict(list)
            for i in test:
                row = questions[i]
                scores, best, signal = rankings[i]
                abstain = float(scores.max()) < threshold
                fused = scores + graph_weight * scores.max() * signal
                docs, packed = (
                    ([], "") if abstain else context.pack(fused, best, budget)
                )
                measured = {
                    "context": len(context.tokens(packed)),
                    "prompt": len(context.tokens(context.prompt(row["query"], packed)))
                    if docs
                    else 0,
                    "abstain": abstain,
                    "answerable": bool(gold[i]),
                    "metrics": relevance(docs, gold[i]) if gold[i] else None,
                }
                by_kind[row["question_type"]].append(measured)
                by_kind["all"].append(measured)
                if method == "GraphRAG" and budget == 1280:
                    full = gold[i] and measured["metrics"][-1]
                    if full or (not gold[i] and abstain):
                        kind = row["question_type"]
                        if i == DEMO_CASES.get(kind) or kind not in examples:
                            examples[kind] = i
            for kind, group in by_kind.items():
                answerable = [item for item in group if item["answerable"]]
                null = [item for item in group if not item["answerable"]]
                metrics = [item["metrics"] for item in answerable]
                results.append(
                    {
                        "method": method,
                        "budget": budget,
                        "group": kind,
                        "questions": len(group),
                        "answerable": len(answerable),
                        "null": len(null),
                        "recall_at_5": mean(x[0] for x in metrics) if metrics else None,
                        "mrr_at_5": mean(x[1] for x in metrics) if metrics else None,
                        "hit_at_5": mean(x[2] for x in metrics) if metrics else None,
                        "all_hops_at_5": mean(x[3] for x in metrics)
                        if metrics
                        else None,
                        "null_rejection": mean(x["abstain"] for x in null)
                        if null
                        else None,
                        "answerable_rejection": mean(x["abstain"] for x in answerable)
                        if answerable
                        else None,
                        "context_tokens": mean(x["context"] for x in group),
                        "prompt_tokens": mean(x["prompt"] for x in group),
                    }
                )
    graph = retriever.as_graph()
    stats = {
        "articles": len(graph["articles"]),
        "entities": len(graph["entities"]),
        "mentions": sum(len(e["mentioned_in"]) for e in graph["entities"]),
        "passages": len(retriever.passages),
        "index_llm_tokens": 0,
    }
    meta = {
        "revision": REVISION,
        "sha256": hashes,
        "graph": stats,
        "dev": len(dev),
        "test": len(test),
        "graph_weight": weight,
        "null_threshold": threshold,
        "examples": examples,
    }
    return results, meta


def write_report(results, meta):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = ROOT / "results"
    report.mkdir(exist_ok=True)
    (report / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (report / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    overall = [row for row in results if row["group"] == "all"]
    fig, axis = plt.subplots(figsize=(8, 4.7), layout="constrained")
    for method, color, marker in (
        ("Vector RAG", "#70798c", "o"),
        ("GraphRAG", "#00695c", "s"),
    ):
        rows = [r for r in overall if r["method"] == method]
        axis.plot(
            [r["context_tokens"] for r in rows],
            [r["recall_at_5"] for r in rows],
            marker=marker,
            color=color,
            label=method,
        )
        for row in rows:
            offset = 8 if method == "GraphRAG" else -15
            axis.annotate(
                str(row["budget"]),
                (row["context_tokens"], row["recall_at_5"]),
                xytext=(5, offset),
                textcoords="offset points",
                color=color,
            )
    frontier = [
        r
        for r in overall
        if not any(
            x["context_tokens"] <= r["context_tokens"]
            and x["recall_at_5"] >= r["recall_at_5"]
            and (x["context_tokens"], x["recall_at_5"])
            != (r["context_tokens"], r["recall_at_5"])
            for x in overall
        )
    ]
    frontier.sort(key=lambda r: r["context_tokens"])
    axis.plot(
        [r["context_tokens"] for r in frontier],
        [r["recall_at_5"] for r in frontier],
        "--",
        color="#a34a08",
        alpha=0.65,
        label="Pareto frontier",
    )
    axis.set(
        title="MultiHopRAG: retrieval quality vs context size",
        xlabel="Mean context tokens per test question (cl100k_base)",
        ylabel="Evidence URL Recall@5 (answerable questions)",
    )
    axis.margins(x=0.11, y=0.12)
    axis.grid(alpha=0.2)
    axis.legend()
    fig.savefig(report / "quality-vs-tokens.png", dpi=180)
    plt.close(fig)
    for r in overall:
        print(
            f"{r['method']:10} {r['budget']:4} | recall {r['recall_at_5']:.3f} "
            f"| all hops {r['all_hops_at_5']:.3f} | tokens {r['context_tokens']:.1f}"
        )


def ask(args, retriever, questions):
    context = Context(retriever)
    meta = json.loads((ROOT / "results/run.json").read_text())
    row = questions[meta["examples"][args.example]] if args.example else None
    question = row["query"] if row else args.question
    weight = meta["graph_weight"] if args.method == "graph" else 0
    lexical, best = retriever.lexical(question)
    maximum = float(lexical.max())
    print(question, f"\nTop lexical similarity: {maximum:.3f}")
    if maximum < meta["null_threshold"]:
        print("Недостаточно данных. Поиск остановлен до передачи контекста модели.")
        return
    scores = lexical + weight * maximum * retriever.graph_signal(question, lexical)
    docs, packed = context.pack(scores, best, args.budget)
    print(f"Context: {len(context.tokens(packed))} tokens")
    for number, doc in enumerate(docs, 1):
        article = retriever.articles[doc]
        print(f"[{number}] {article['title']}\n    {article['url']}")
    if weight:
        for name, neighbors in zip(
            retriever.entities, retriever.entity_docs, strict=False
        ):
            shared = [docs.index(doc) + 1 for doc in neighbors if doc in docs]
            if len(shared) > 1:
                print(f"Graph link: {name} → {shared}")
    if args.generate and packed:
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": context.prompt(question, packed)}],
            "format": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
                "additionalProperties": False,
            },
            "stream": False,
            "options": {"temperature": 0, "num_predict": 180},
        }
        request = Request(
            "http://127.0.0.1:11434/api/chat",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=180) as response:
            result = json.load(response)
        answer = json.loads(result["message"]["content"])
        print(answer["answer"])
        print(
            f"Ollama: {result.get('prompt_eval_count')} input tokens, "
            f"{result.get('eval_count')} output tokens"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("evaluate")
    graph_cmd = sub.add_parser("graph")
    graph_cmd.add_argument("--entity", help="Show articles linked to this entity")
    demo = sub.add_parser("ask")
    examples = demo.add_mutually_exclusive_group(required=True)
    examples.add_argument("--question")
    examples.add_argument(
        "--example",
        choices=("comparison_query", "temporal_query", "inference_query", "null_query"),
    )
    demo.add_argument("--method", choices=("graph", "vector"), default="graph")
    demo.add_argument("--budget", type=int, choices=BUDGETS, default=1280)
    demo.add_argument("--generate", action="store_true")
    demo.add_argument("--model", default="llama3.1:8b")
    args = parser.parse_args()
    articles, questions, hashes = load()
    retriever = Retriever(articles)
    if args.command == "graph":
        directory = ROOT / "index"
        directory.mkdir(exist_ok=True)
        graph_path = directory / "graph.json"
        graph_path.write_text(
            json.dumps(retriever.as_graph(), ensure_ascii=False, indent=2)
        )
        print(graph_path)
        if args.entity:
            entity = args.entity.strip().lower()
            if entity not in retriever.entity_ids:
                parser.error(f"Entity not found: {entity}")
            for i in retriever.entity_docs[retriever.entity_ids[entity]]:
                article = articles[i]
                print(f"{entity} → [{i}] {article['title']} — {article['url']}")
    elif args.command == "evaluate":
        write_report(*evaluate(retriever, Context(retriever), questions, hashes))
    else:
        ask(args, retriever, questions)


if __name__ == "__main__":
    main()
