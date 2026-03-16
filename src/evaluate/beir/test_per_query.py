"""Tests for per-query IR evaluation functions."""

import pytest

from src.evaluate.beir.per_query import (
    _pytrec_key_to_beir,
    evaluate_per_query,
    mrr_per_query,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_qrels_and_results():
    """Create small qrels/results for deterministic testing.

    3 queries, 5 documents. Known relevance and ranking so we can
    hand-compute expected metrics.
    """
    qrels = {
        "q1": {"d1": 1, "d2": 0, "d3": 1},
        "q2": {"d2": 1, "d4": 1},
        "q3": {"d5": 1},
    }
    # Results: doc_id -> score (higher = better rank)
    results = {
        "q1": {"d1": 0.9, "d2": 0.8, "d3": 0.7, "d4": 0.6, "d5": 0.5},
        "q2": {"d4": 0.9, "d2": 0.7, "d1": 0.5, "d3": 0.3, "d5": 0.1},
        "q3": {"d1": 0.9, "d2": 0.8, "d3": 0.7, "d4": 0.6, "d5": 0.5},
    }
    return qrels, results


# ---------------------------------------------------------------------------
# Key normalization tests
# ---------------------------------------------------------------------------


def test_pytrec_key_to_beir_ndcg():
    # Arrange
    key = "ndcg_cut_10"

    # Act
    result = _pytrec_key_to_beir(key)

    # Assert
    assert result == "NDCG@10"


def test_pytrec_key_to_beir_map():
    # Arrange
    key = "map_cut_100"

    # Act
    result = _pytrec_key_to_beir(key)

    # Assert
    assert result == "MAP@100"


def test_pytrec_key_to_beir_recall():
    # Arrange
    key = "recall_1000"

    # Act
    result = _pytrec_key_to_beir(key)

    # Assert
    assert result == "Recall@1000"


def test_pytrec_key_to_beir_precision():
    # Arrange
    key = "P_5"

    # Act
    result = _pytrec_key_to_beir(key)

    # Assert
    assert result == "P@5"


# ---------------------------------------------------------------------------
# evaluate_per_query tests
# ---------------------------------------------------------------------------


def test_evaluate_per_query_returns_all_k_values():
    # Arrange
    qrels, results = _make_qrels_and_results()
    k_values = [1, 3, 5, 10]

    # Act
    aggregated, per_query = evaluate_per_query(qrels, results, k_values)

    # Assert — aggregated has all metric groups
    assert "ndcg" in aggregated
    assert "map" in aggregated
    assert "recall" in aggregated
    assert "precision" in aggregated

    # Each group has entries for all k values
    for k in k_values:
        assert f"NDCG@{k}" in aggregated["ndcg"]
        assert f"MAP@{k}" in aggregated["map"]
        assert f"Recall@{k}" in aggregated["recall"]
        assert f"P@{k}" in aggregated["precision"]


def test_evaluate_per_query_per_query_structure():
    # Arrange
    qrels, results = _make_qrels_and_results()
    k_values = [1, 5]

    # Act
    _, per_query = evaluate_per_query(qrels, results, k_values)

    # Assert — per_query has an entry for each query with BEIR-format keys
    assert set(per_query.keys()) == {"q1", "q2", "q3"}
    for qid in per_query:
        assert "NDCG@1" in per_query[qid]
        assert "NDCG@5" in per_query[qid]
        assert "Recall@1" in per_query[qid]
        assert "P@5" in per_query[qid]


def test_evaluate_per_query_aggregation_is_mean():
    # Arrange
    qrels, results = _make_qrels_and_results()
    k_values = [1, 5]

    # Act
    aggregated, per_query = evaluate_per_query(qrels, results, k_values)

    # Assert — aggregated values equal mean of per-query values
    for metric_key in ["NDCG@1", "NDCG@5"]:
        per_query_values = [per_query[qid][metric_key] for qid in per_query]
        expected_mean = round(sum(per_query_values) / len(per_query_values), 5)
        assert aggregated["ndcg"][metric_key] == expected_mean


def test_evaluate_per_query_ignores_identical_ids():
    # Arrange — query "q1" has doc "q1" in results
    qrels = {"q1": {"d1": 1}}
    results = {"q1": {"q1": 0.99, "d1": 0.5}}
    k_values = [1]

    # Act
    aggregated, per_query = evaluate_per_query(
        qrels, results, k_values, ignore_identical_ids=True
    )

    # Assert — d1 is the top result (q1 removed), so NDCG@1 should be 1.0
    assert aggregated["ndcg"]["NDCG@1"] == 1.0


def test_evaluate_per_query_matches_beir():
    """Verify aggregated values match BEIR's EvaluateRetrieval.evaluate()."""
    # Arrange
    qrels, results = _make_qrels_and_results()
    k_values = [1, 3, 5, 10]

    from beir.retrieval.evaluation import EvaluateRetrieval

    retriever = EvaluateRetrieval(k_values=k_values)
    beir_ndcg, beir_map, beir_recall, beir_precision = retriever.evaluate(
        qrels, results, k_values
    )

    # Act
    aggregated, _ = evaluate_per_query(qrels, results, k_values)

    # Assert — our aggregated values match BEIR exactly
    for k in k_values:
        assert aggregated["ndcg"][f"NDCG@{k}"] == beir_ndcg[f"NDCG@{k}"]
        assert aggregated["map"][f"MAP@{k}"] == beir_map[f"MAP@{k}"]
        assert aggregated["recall"][f"Recall@{k}"] == beir_recall[f"Recall@{k}"]
        assert aggregated["precision"][f"P@{k}"] == beir_precision[f"P@{k}"]


# ---------------------------------------------------------------------------
# mrr_per_query tests
# ---------------------------------------------------------------------------


def test_mrr_per_query_structure():
    # Arrange
    qrels, results = _make_qrels_and_results()
    k_values = [1, 5, 10]

    # Act
    aggregated, per_query = mrr_per_query(qrels, results, k_values)

    # Assert
    for k in k_values:
        assert f"MRR@{k}" in aggregated
    assert set(per_query.keys()) == {"q1", "q2", "q3"}
    for qid in per_query:
        for k in k_values:
            assert f"MRR@{k}" in per_query[qid]


def test_mrr_per_query_known_values():
    # Arrange — q1: d1 is rank 1 (relevant), q2: d4 is rank 1 (relevant),
    # q3: d5 is rank 5 (relevant)
    qrels, results = _make_qrels_and_results()
    k_values = [1, 5]

    # Act
    aggregated, per_query = mrr_per_query(qrels, results, k_values)

    # Assert
    # q1: first relevant (d1) at rank 1 → RR=1.0
    assert per_query["q1"]["MRR@1"] == 1.0
    assert per_query["q1"]["MRR@5"] == 1.0

    # q2: first relevant (d4) at rank 1 → RR=1.0
    assert per_query["q2"]["MRR@1"] == 1.0
    assert per_query["q2"]["MRR@5"] == 1.0

    # q3: d5 is relevant, but at rank 5 → RR@1=0.0, RR@5=1/5=0.2
    assert per_query["q3"]["MRR@1"] == 0.0
    assert per_query["q3"]["MRR@5"] == 0.2


def test_mrr_per_query_aggregation_matches_beir():
    """Verify aggregated MRR matches BEIR's mrr() function."""
    # Arrange
    qrels, results = _make_qrels_and_results()
    k_values = [1, 3, 5, 10]

    from beir.retrieval.evaluation import EvaluateRetrieval

    retriever = EvaluateRetrieval(k_values=k_values)
    from typing import cast as typecast
    beir_mrr = typecast(
        dict[str, float],
        retriever.evaluate_custom(qrels, results, k_values, metric="mrr"),
    )

    # Act
    aggregated, _ = mrr_per_query(qrels, results, k_values)

    # Assert
    for k in k_values:
        assert aggregated[f"MRR@{k}"] == beir_mrr[f"MRR@{k}"]
