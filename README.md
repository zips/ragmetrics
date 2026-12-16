# ragmetrics

[![CI](https://github.com/zips/ragmetrics/actions/workflows/ci.yml/badge.svg)](https://github.com/zips/ragmetrics/actions/workflows/ci.yml)

Score the retrieval half of a RAG system: did it find the right documents, and how high did it rank them?

When a RAG answer is wrong, the usual cause is that the right passage never reached the model. You cannot fix that by rewording the prompt. ragmetrics measures the retriever on its own: give it the documents that should be found for each question and the documents your retriever returned, and it reports recall, precision, hit rate, MRR, MAP and nDCG. Then change the chunk size, the embedding model or the reranker, and see whether the numbers went up. Python, standard library only, one file.

```console
$ ragmetrics relevant.jsonl new.jsonl --k 1,2 --baseline old.jsonl --worst 2
3 queries scored, 0 with no results, 0 skipped (no relevant documents)
mrr           0.500   +0.333 vs baseline
map           0.417   +0.250 vs baseline
recall@1      0.333   +0.333 vs baseline
precision@1   0.333   +0.333 vs baseline
hit@1         0.333   +0.333 vs baseline
ndcg@1        0.333   +0.333 vs baseline
recall@2      0.500   +0.167 vs baseline
precision@2   0.333   +0.167 vs baseline
hit@2         0.667   +0.333 vs baseline
ndcg@2        0.462   +0.252 vs baseline

Lowest recall@2:
  warranty  recall@2 0.00  mrr 0.00
  shipping  recall@2 0.50  mrr 0.50
```

## Install

```bash
pip install git+https://github.com/zips/ragmetrics
```

Or copy `src/ragmetrics.py` into your project. It has no dependencies.

## The two files

Both are JSON Lines, one question per line, matched by `query_id`.

What should be found, written once by hand:

```json
{"query_id": "refunds", "relevant": ["kb-12"]}
{"query_id": "shipping", "relevant": ["kb-3", "kb-4"]}
```

What your retriever returned, best first:

```json
{"query_id": "refunds", "retrieved": ["kb-12", "kb-1"]}
{"query_id": "shipping", "retrieved": ["kb-1", "kb-3"]}
```

If some documents matter more than others, give grades instead of a list: `"relevant": {"kb-3": 3, "kb-4": 1}`. Grades change nDCG; the other metrics treat any grade above zero as relevant.

## What the numbers mean

| Metric | Question it answers |
| --- | --- |
| `recall@k` | Of the documents that should be found, what share is in the top k? The one to watch if the model reads all k |
| `precision@k` | What share of the top k is relevant? Low precision means the model is reading noise |
| `hit@k` | For what share of questions is at least one right document in the top k? |
| `mrr` | How high is the first right document, on average? 1.0 means always first, 0.5 means second |
| `map` | Like MRR, but counts every right document, not only the first |
| `ndcg@k` | How close is the ordering to the ideal one? Uses grades if you gave them |

All are between 0 and 1, and higher is better.

## Options

| Option | Meaning |
| --- | --- |
| `--k 1,5,10` | The cut-offs to report. This is the default |
| `--baseline FILE` | A second retrieved file; shows the change against it |
| `--worst N` | List the N questions with the lowest recall, to see where retrieval fails |
| `--json` | The full report, with per-question numbers |

As a library:

```python
from ragmetrics import evaluate

report = evaluate(relevant={"q1": ["doc-3", "doc-7"]}, retrieved={"q1": ["doc-7", "doc-1", "doc-3"]}, ks=[1, 3])
report["recall@3"]             # 1.0
report["per_query"]["q1"]      # every metric for one question
```

## How edge cases are scored

- A question with no retrieved entry scores zero on everything and is counted under "with no results".
- A question with no relevant documents cannot be scored. It is left out and counted as skipped.
- A document returned twice is counted once.
- `precision@k` divides by k even when fewer than k results came back.
- Document ids are compared as text, so `7` and `"7"` are the same id.

## Limits

- It scores retrieval only. It does not judge the generated answer.
- The numbers are only as good as your list of relevant documents. If a correct passage is missing from that list, finding it counts as a miss.
- Small test sets give noisy numbers. With 20 questions, one question is five points of recall.
- Ids must match exactly between the two files. If you re-chunk your documents, the chunk ids change and the relevant list has to be rebuilt.

## Develop

```bash
pip install -e ".[dev]"
pytest
```

MIT licensed.
