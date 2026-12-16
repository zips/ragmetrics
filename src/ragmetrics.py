"""ragmetrics: score the retrieval half of a RAG system.

Given which documents should have been found for each question, and which
ones your retriever returned, it reports recall, precision, hit rate, MRR,
MAP and nDCG at the cut-offs you choose. Standard library only.

    from ragmetrics import evaluate
    report = evaluate(
        relevant={"q1": ["doc-3", "doc-7"]},
        retrieved={"q1": ["doc-7", "doc-1", "doc-3"]},
        ks=[1, 3],
    )
    report["recall@3"]   # 1.0
"""

from __future__ import annotations

import json
import math
import sys
from typing import Iterable, Mapping, Sequence

__version__ = "0.1.0"

Grades = Mapping[str, float]


def _grades(relevant: Iterable[str] | Grades) -> dict[str, float]:
    """Accept a plain list of relevant ids, or a mapping of id to a grade above zero."""
    if isinstance(relevant, Mapping):
        return {str(doc): float(grade) for doc, grade in relevant.items() if float(grade) > 0}
    return {str(doc): 1.0 for doc in relevant}


def _unique(retrieved: Sequence[str]) -> list[str]:
    """A retriever that returns the same document twice gets credit for it once."""
    seen: set[str] = set()
    return [doc for doc in map(str, retrieved) if not (doc in seen or seen.add(doc))]


def recall_at(relevant: Iterable[str] | Grades, retrieved: Sequence[str], k: int) -> float:
    """The share of the relevant documents that appear in the top k."""
    wanted = _grades(relevant)
    return sum(doc in wanted for doc in _unique(retrieved)[:k]) / len(wanted) if wanted else 0.0


def precision_at(relevant: Iterable[str] | Grades, retrieved: Sequence[str], k: int) -> float:
    """The share of the top k that is relevant. Missing results count against it."""
    wanted = _grades(relevant)
    return sum(doc in wanted for doc in _unique(retrieved)[:k]) / k


def hit_at(relevant: Iterable[str] | Grades, retrieved: Sequence[str], k: int) -> float:
    """1 if at least one relevant document is in the top k, else 0."""
    wanted = _grades(relevant)
    return float(any(doc in wanted for doc in _unique(retrieved)[:k]))


def reciprocal_rank(relevant: Iterable[str] | Grades, retrieved: Sequence[str]) -> float:
    """1 / position of the first relevant document, or 0 if there is none."""
    wanted = _grades(relevant)
    return next((1 / rank for rank, doc in enumerate(_unique(retrieved), 1) if doc in wanted), 0.0)


def average_precision(relevant: Iterable[str] | Grades, retrieved: Sequence[str]) -> float:
    """Precision measured at each relevant document found, averaged over all relevant documents."""
    wanted = _grades(relevant)
    found = 0
    total = 0.0
    for rank, doc in enumerate(_unique(retrieved), 1):
        if doc in wanted:
            found += 1
            total += found / rank
    return total / len(wanted) if wanted else 0.0


def ndcg_at(relevant: Iterable[str] | Grades, retrieved: Sequence[str], k: int) -> float:
    """How close the top k is to the ideal ordering, rewarding relevant documents placed higher."""
    wanted = _grades(relevant)
    gain = sum(wanted.get(doc, 0.0) / math.log2(rank + 1) for rank, doc in enumerate(_unique(retrieved)[:k], 1))
    ideal = sum(grade / math.log2(rank + 1) for rank, grade in enumerate(sorted(wanted.values(), reverse=True)[:k], 1))
    return gain / ideal if ideal else 0.0


def evaluate(relevant: Mapping[str, Iterable[str] | Grades], retrieved: Mapping[str, Sequence[str]], ks: Sequence[int] = (1, 5, 10)) -> dict:
    """Average every metric over the queries in ``relevant``.

    A query with no entry in ``retrieved`` scores zero: a retriever that
    returns nothing has failed that query. Queries that have no relevant
    documents cannot be scored and are left out; they are counted in
    ``skipped``. The per-query numbers are under ``per_query``.
    """
    if not ks or any(not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError("ks must be whole numbers above zero")
    per_query: dict[str, dict[str, float]] = {}
    skipped = 0
    for query, wanted in relevant.items():
        grades = _grades(wanted)
        if not grades:
            skipped += 1
            continue
        got = retrieved.get(query, [])
        row = {"mrr": reciprocal_rank(grades, got), "map": average_precision(grades, got)}
        for k in ks:
            row[f"recall@{k}"] = recall_at(grades, got, k)
            row[f"precision@{k}"] = precision_at(grades, got, k)
            row[f"hit@{k}"] = hit_at(grades, got, k)
            row[f"ndcg@{k}"] = ndcg_at(grades, got, k)
        per_query[str(query)] = row
    if not per_query:
        raise ValueError("no query has any relevant documents, so there is nothing to score")
    names = list(next(iter(per_query.values())))
    report: dict = {name: sum(row[name] for row in per_query.values()) / len(per_query) for name in names}
    report.update(queries=len(per_query), skipped=skipped, unanswered=sum(q not in retrieved for q in per_query), per_query=per_query)
    return report


def load(path: str, field: str) -> dict:
    """Read a JSON Lines file of {"query_id": ..., field: ...} objects into a mapping."""
    out: dict = {}
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                out[str(row["query_id"])] = row[field]
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f'{path} line {number}: expected an object with "query_id" and "{field}" ({error})') from None
    return out


USAGE = "usage: ragmetrics <relevant.jsonl> <retrieved.jsonl> [--k 1,5,10] [--baseline other.jsonl] [--worst N] [--json]"


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    options = {"--k": "1,5,10", "--baseline": "", "--worst": "0"}
    as_json = "--json" in args
    files: list[str] = []
    try:
        while args:
            arg = args.pop(0)
            if arg in options:
                options[arg] = args.pop(0)
            elif arg == "--json":
                continue
            elif arg.startswith("-"):
                raise IndexError
            else:
                files.append(arg)
        ks = [int(k) for k in options["--k"].split(",")]
        worst = int(options["--worst"])
        if len(files) != 2:
            raise IndexError
    except (IndexError, ValueError):
        print(USAGE, file=sys.stderr)
        return 2
    try:
        relevant = load(files[0], "relevant")
        report = evaluate(relevant, load(files[1], "retrieved"), ks)
        baseline = evaluate(relevant, load(options["--baseline"], "retrieved"), ks) if options["--baseline"] else None
    except (OSError, ValueError) as error:
        print(f"ragmetrics: {error}", file=sys.stderr)
        return 1

    if as_json:
        print(json.dumps(report, indent=2))
        return 0
    metrics = [name for name in report if name not in ("queries", "skipped", "unanswered", "per_query")]
    print(f"{report['queries']} queries scored, {report['unanswered']} with no results, {report['skipped']} skipped (no relevant documents)")
    for name in metrics:
        line = f"{name:<14}{report[name]:.3f}"
        if baseline:
            line += f"   {report[name] - baseline[name]:+.3f} vs baseline"
        print(line)
    if worst > 0:
        key = f"recall@{max(ks)}"
        ranked = sorted(report["per_query"].items(), key=lambda item: (item[1][key], item[1]["mrr"], item[0]))[:worst]
        print(f"\nLowest {key}:")
        for query, row in ranked:
            print(f"  {query}  {key} {row[key]:.2f}  mrr {row['mrr']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
