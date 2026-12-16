import json
import math

import pytest

import ragmetrics
from ragmetrics import average_precision, evaluate, hit_at, ndcg_at, precision_at, recall_at, reciprocal_rank

RELEVANT = ["a", "b", "c"]
RETRIEVED = ["x", "a", "y", "b", "z"]


def test_recall_precision_and_hit():
    assert recall_at(RELEVANT, RETRIEVED, 1) == 0
    assert recall_at(RELEVANT, RETRIEVED, 2) == pytest.approx(1 / 3)
    assert recall_at(RELEVANT, RETRIEVED, 5) == pytest.approx(2 / 3)
    assert precision_at(RELEVANT, RETRIEVED, 2) == 0.5
    assert precision_at(RELEVANT, RETRIEVED, 10) == 0.2, "missing results count against precision"
    assert (hit_at(RELEVANT, RETRIEVED, 1), hit_at(RELEVANT, RETRIEVED, 2)) == (0, 1)


def test_rank_based_metrics():
    assert reciprocal_rank(RELEVANT, RETRIEVED) == 0.5
    assert reciprocal_rank(RELEVANT, ["x", "y"]) == 0
    # relevant found at ranks 2 and 4: (1/2 + 2/4) / 3 relevant documents
    assert average_precision(RELEVANT, RETRIEVED) == pytest.approx(1 / 3)
    assert average_precision(["a"], ["a"]) == 1


def test_ndcg_rewards_better_ordering_and_respects_grades():
    assert ndcg_at(["a"], ["a", "x"], 2) == 1
    assert ndcg_at(["a"], ["x", "a"], 2) == pytest.approx(1 / math.log2(3))
    assert ndcg_at(["a", "b"], ["a", "b"], 2) == 1
    graded = {"best": 3, "ok": 1, "bad": 0}
    assert ndcg_at(graded, ["best", "ok"], 2) == 1
    assert ndcg_at(graded, ["ok", "best"], 2) < 1
    assert ndcg_at(graded, ["bad"], 1) == 0, "a grade of zero is not relevant"
    assert recall_at(graded, ["bad", "ok"], 2) == 0.5


def test_duplicates_are_counted_once_and_empty_inputs_are_zero():
    assert recall_at(["a", "b"], ["a", "a", "a"], 3) == 0.5
    assert average_precision(["a", "b"], ["a", "a", "b"]) == 1
    assert recall_at([], ["a"], 1) == 0
    assert ndcg_at([], ["a"], 1) == 0
    assert recall_at(["a"], [], 5) == 0
    assert recall_at([1, 2], ["1", "2"], 2) == 1, "ids are compared as text"


def test_evaluate_averages_and_reports_gaps():
    report = evaluate(
        relevant={"q1": ["a"], "q2": ["b", "c"], "q3": ["d"], "q4": []},
        retrieved={"q1": ["a", "x"], "q2": ["x", "b"], "extra": ["z"]},
        ks=[1, 2],
    )
    assert (report["queries"], report["skipped"], report["unanswered"]) == (3, 1, 1)
    assert report["hit@1"] == pytest.approx(1 / 3)
    assert report["recall@2"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert report["mrr"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert report["per_query"]["q3"]["recall@2"] == 0
    assert set(report["per_query"]) == {"q1", "q2", "q3"}


def test_evaluate_refuses_bad_input():
    with pytest.raises(ValueError, match="nothing to score"):
        evaluate({"q": []}, {})
    for ks in ([], [0], [1.5]):
        with pytest.raises(ValueError, match="whole numbers"):
            evaluate({"q": ["a"]}, {}, ks)


@pytest.fixture
def files(tmp_path):
    def write(name, rows):
        path = tmp_path / name
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n\n", encoding="utf-8")
        return str(path)

    relevant = write("relevant.jsonl", [{"query_id": "refunds", "relevant": ["kb-12"]}, {"query_id": "shipping", "relevant": ["kb-3", "kb-4"]}, {"query_id": "warranty", "relevant": ["kb-9"]}])
    new = write("new.jsonl", [{"query_id": "refunds", "retrieved": ["kb-12", "kb-1"]}, {"query_id": "shipping", "retrieved": ["kb-1", "kb-3"]}, {"query_id": "warranty", "retrieved": ["kb-2", "kb-5"]}])
    old = write("old.jsonl", [{"query_id": "refunds", "retrieved": ["kb-1", "kb-12"]}, {"query_id": "shipping", "retrieved": ["kb-1", "kb-2"]}])
    return relevant, new, old, write


def test_command_prints_a_table_with_a_baseline_and_the_worst_queries(files, capsys):
    relevant, new, old, _ = files
    assert ragmetrics.main([relevant, new, "--k", "1,2", "--baseline", old, "--worst", "2"]) == 0
    out = capsys.readouterr().out
    assert "3 queries scored, 0 with no results, 0 skipped" in out
    assert "hit@1         0.333   +0.333 vs baseline" in out
    assert "recall@2      0.500   +0.167 vs baseline" in out
    assert out.index("warranty") < out.index("shipping"), "the query with nothing found comes first"
    assert "refunds" not in out.split("Lowest recall@2:")[1]


def test_command_json_and_errors(files, capsys, tmp_path):
    relevant, new, _, write = files
    assert ragmetrics.main([relevant, new, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["queries"] == 3 and "recall@10" in report and "warranty" in report["per_query"]

    broken = write("broken.jsonl", [{"query": "x"}])
    assert ragmetrics.main([relevant, broken]) == 1
    assert 'line 1: expected an object with "query_id" and "retrieved"' in capsys.readouterr().err
    assert ragmetrics.main([relevant, str(tmp_path / "missing.jsonl")]) == 1
    for bad in ([], [relevant], [relevant, new, "--k", "a"], [relevant, new, "--nope"], [relevant, new, "--k"]):
        assert ragmetrics.main(bad) == 2
