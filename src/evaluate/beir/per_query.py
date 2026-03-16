"""Per-query IR evaluation functions.

Bypasses BEIR's aggregation-only wrappers to preserve per-query scores
needed for paired statistical tests (t-tests, effect sizes, confidence
intervals).

Functions call ``pytrec_eval`` directly and return both per-query dicts
and macro-averaged aggregates identical to BEIR's output.
"""

from __future__ import annotations

import logging
from typing import Any

import pytrec_eval

logger = logging.getLogger(__name__)

# pytrec_eval key -> BEIR display key
_PYTREC_TO_BEIR: dict[str, str] = {
    "ndcg_cut": "NDCG",
    "map_cut": "MAP",
    "recall": "Recall",
    "P": "P",
}


def _pytrec_key_to_beir(pytrec_key: str) -> str:
    """Convert pytrec_eval metric key to BEIR display format.

    Examples:
        ``ndcg_cut_10`` -> ``NDCG@10``
        ``map_cut_100`` -> ``MAP@100``
        ``recall_1000`` -> ``Recall@1000``
        ``P_5``         -> ``P@5``
    """
    for prefix, display in _PYTREC_TO_BEIR.items():
        pytrec_prefix = prefix + "_"
        if pytrec_key.startswith(pytrec_prefix):
            k_value = pytrec_key[len(pytrec_prefix):]
            return f"{display}@{k_value}"
    return pytrec_key


def evaluate_per_query(
    qrels: dict[str, dict[str, int]],
    results: dict[str, dict[str, float]],
    k_values: list[int],
    *,
    ignore_identical_ids: bool = True,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Evaluate IR metrics per query using pytrec_eval.

    Mirrors BEIR's ``EvaluateRetrieval.evaluate()`` but preserves per-query
    scores instead of discarding them after averaging.

    Args:
        qrels: Ground truth relevance judgments
            ``{query_id: {doc_id: relevance_score}}``.
        results: Retrieved results ``{query_id: {doc_id: score}}``.
        k_values: List of cutoff values (e.g. ``[1, 3, 5, 10, 100, 1000]``).
        ignore_identical_ids: Remove documents where ``doc_id == query_id``
            (same as BEIR default behaviour).

    Returns:
        A 2-tuple:

        ``aggregated`` – nested dict keyed by metric type then metric name,
        matching BEIR's structure::

            {
                "ndcg": {"NDCG@1": 0.052, "NDCG@10": 0.057, ...},
                "map":  {"MAP@1": 0.020, ...},
                "recall": {"Recall@10": 0.062, ...},
                "precision": {"P@10": 0.030, ...},
            }

        ``per_query`` – ``{query_id: {"NDCG@10": float, ...}}`` with
        BEIR-style keys for all metric×k combinations.
    """
    # Remove identical query-doc IDs (same as BEIR lines 75-84)
    if ignore_identical_ids:
        for qid in list(results.keys()):
            if qid in results[qid]:
                results[qid].pop(qid)

    # Build metric strings exactly as BEIR does
    k_str = ",".join(str(k) for k in k_values)
    metric_strings = {
        f"map_cut.{k_str}",
        f"ndcg_cut.{k_str}",
        f"recall.{k_str}",
        f"P.{k_str}",
    }

    evaluator = pytrec_eval.RelevanceEvaluator(qrels, metric_strings)
    scores: dict[str, dict[str, float]] = evaluator.evaluate(results)

    # Accumulate sums for averaging and build per-query dict
    n_queries = len(scores)
    sums: dict[str, float] = {}
    per_query: dict[str, dict[str, float]] = {}

    for query_id, query_scores in scores.items():
        pq_entry: dict[str, float] = {}
        for pytrec_key, value in query_scores.items():
            beir_key = _pytrec_key_to_beir(pytrec_key)
            pq_entry[beir_key] = value
            sums[beir_key] = sums.get(beir_key, 0.0) + value
        per_query[query_id] = pq_entry

    # Build aggregated dict grouped by metric type (matching BEIR's return)
    aggregated: dict[str, dict[str, float]] = {
        "ndcg": {},
        "map": {},
        "recall": {},
        "precision": {},
    }

    type_map = {"NDCG": "ndcg", "MAP": "map", "Recall": "recall", "P": "precision"}

    for beir_key, total in sums.items():
        avg = round(total / n_queries, 5)
        # Determine which group this metric belongs to
        prefix = beir_key.split("@")[0]
        group = type_map.get(prefix)
        if group:
            aggregated[group][beir_key] = avg

    return aggregated, per_query


def mrr_per_query(
    qrels: dict[str, dict[str, int]],
    results: dict[str, dict[str, float]],
    k_values: list[int],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Compute MRR per query, preserving per-query reciprocal ranks.

    Reimplements BEIR's ``mrr()`` but keeps ``{query_id: {"MRR@k": float}}``
    instead of averaging immediately.

    Args:
        qrels: Ground truth relevance judgments.
        results: Retrieved results.
        k_values: Cutoff values.

    Returns:
        A 2-tuple:

        ``aggregated`` – ``{"MRR@1": float, "MRR@10": float, ...}``

        ``per_query`` – ``{query_id: {"MRR@1": float, "MRR@10": float, ...}}``
    """
    k_max = max(k_values)

    # Sort results by score descending per query
    top_hits: dict[str, list[tuple[str, float]]] = {}
    for query_id, doc_scores in results.items():
        top_hits[query_id] = sorted(
            doc_scores.items(), key=lambda item: item[1], reverse=True
        )[:k_max]

    # Compute per-query MRR
    per_query: dict[str, dict[str, float]] = {}
    sums: dict[str, float] = {f"MRR@{k}": 0.0 for k in k_values}

    for query_id in top_hits:
        query_relevant_docs = {
            doc_id
            for doc_id in qrels.get(query_id, {})
            if qrels[query_id][doc_id] > 0
        }
        pq_entry: dict[str, float] = {}
        for k in k_values:
            rr = 0.0
            for rank, (doc_id, _score) in enumerate(top_hits[query_id][:k]):
                if doc_id in query_relevant_docs:
                    rr = 1.0 / (rank + 1)
                    break
            key = f"MRR@{k}"
            pq_entry[key] = rr
            sums[key] += rr
        per_query[query_id] = pq_entry

    # Average over all queries in qrels (same denominator as BEIR)
    n_qrels = len(qrels)
    aggregated = {key: round(total / n_qrels, 5) for key, total in sums.items()}

    return aggregated, per_query
