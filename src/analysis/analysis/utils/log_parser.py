"""Parse IR metrics from hyperparameter search log files.

Log files contain baseline metrics (individual lines) and per-experiment
comparison tables with all k values (1, 3, 5, 10, 100, 1000).
"""

import re
from pathlib import Path
from typing import Any


def parse_baseline_metrics(log_path: str | Path) -> dict[str, float]:
    """Parse baseline IR metrics from a hyperparameter search log file.

    Looks for individual metric lines between "RUNNING BASELINE EVALUATION"
    and "EMBEDDING CORPUS" headers.

    Args:
        log_path: Path to the .log file.

    Returns:
        Dict mapping metric names to values, e.g.
        ``{"NDCG@10": 0.0573, "Recall@1000": 0.4178, ...}``.
        Keys are normalized to the format used in the log (e.g. "NDCG@10",
        "Recall@1000", "MAP@10", "P@10", "MRR@10").
    """
    text = Path(log_path).read_text()

    # Extract the baseline section
    baseline_start = text.find("RUNNING BASELINE EVALUATION")
    embedding_start = text.find("EMBEDDING CORPUS", baseline_start)
    if baseline_start == -1 or embedding_start == -1:
        return {}

    baseline_section = text[baseline_start:embedding_start]

    # Parse individual metric lines: "INFO: METRIC@K: VALUE"
    metrics: dict[str, float] = {}
    pattern = re.compile(r"INFO: ((?:NDCG|MAP|Recall|P|MRR)@\d+): ([\d.]+)")
    for match in pattern.finditer(baseline_section):
        name, value = match.group(1), float(match.group(2))
        metrics[name] = value

    return metrics


def parse_experiment_metrics(log_path: str | Path) -> list[dict[str, Any]]:
    """Parse per-experiment IR metrics from comparison tables in a log file.

    Each experiment has a ``RESULTS:`` header followed by a comparison table.
    The table lines have the format::

        NDCG@10   0.0573    0.0552

    where the first value is baseline and the second is the experiment.

    Args:
        log_path: Path to the .log file.

    Returns:
        List of dicts, each containing:
        - ``decorrelation``: lowercase decorrelation config string
        - ``clustering``: lowercase clustering config string
        - ``p``: float p value
        - ``ir_metrics``: dict mapping metric names to float values
          (e.g. ``{"NDCG@10": 0.0552, "Recall@1000": 0.4159, ...}``)
    """
    text = Path(log_path).read_text()

    # Split into experiment blocks by RESULTS: headers
    # Pattern: "RESULTS: DECORR | CLUST | p=VALUE"
    results_pattern = re.compile(
        r"INFO: RESULTS: (.+?) \| (.+?) \| p=([\d.]+)"
    )
    # Comparison table metric line: "  MetricName  baseline_val  experiment_val"
    metric_line_pattern = re.compile(
        r"^\s*((?:NDCG|MAP|Recall|P|MRR)@\d+)\s+([\d.]+)\s+([\d.]+)\s*$",
        re.MULTILINE,
    )

    experiments = []
    results_matches = list(results_pattern.finditer(text))

    for i, rmatch in enumerate(results_matches):
        decorrelation = rmatch.group(1).lower()
        clustering = rmatch.group(2).lower()
        p_value = float(rmatch.group(3))

        # Extract comparison table between this RESULTS and the next one
        # (or end of file)
        start = rmatch.end()
        end = results_matches[i + 1].start() if i + 1 < len(results_matches) else len(text)
        block = text[start:end]

        # Parse metric lines from the comparison table
        ir_metrics: dict[str, float] = {}
        for mmatch in metric_line_pattern.finditer(block):
            metric_name = mmatch.group(1)
            experiment_value = float(mmatch.group(3))
            ir_metrics[metric_name] = experiment_value

        experiments.append({
            "decorrelation": decorrelation,
            "clustering": clustering,
            "p": p_value,
            "ir_metrics": ir_metrics,
        })

    return experiments


def enrich_results_with_log(
    json_data: list[dict[str, Any]],
    log_path: str | Path,
) -> list[dict[str, Any]]:
    """Merge JSON results with extended metrics parsed from the log file.

    The JSON results only contain @10 metrics. The log file has all k values
    (1, 3, 5, 10, 100, 1000). This function adds the extended metrics to each
    JSON result entry under the ``ir_metrics_full`` key.

    Matching is done by (decorrelation, clustering, p) tuple.

    Args:
        json_data: Results loaded from JSON (list of dicts with "decorrelation",
            "clustering", "p", "ir_metrics" keys).
        log_path: Path to the corresponding .log file.

    Returns:
        The same list with an added ``ir_metrics_full`` key on each entry
        containing the full metric dict from the log. Unmatched entries
        get an empty dict.
    """
    log_experiments = parse_experiment_metrics(log_path)

    # Build lookup by (decorrelation, clustering, p), case-insensitive
    # Log values are fully lowercased (from uppercase headers), while JSON
    # preserves original casing (e.g. "True" vs "true").
    lookup: dict[tuple[str, str, float], dict[str, float]] = {}
    for exp in log_experiments:
        key = (exp["decorrelation"].lower(), exp["clustering"].lower(), exp["p"])
        lookup[key] = exp["ir_metrics"]

    for entry in json_data:
        key = (
            entry["decorrelation"].lower(),
            entry["clustering"].lower(),
            entry["p"],
        )
        entry["ir_metrics_full"] = lookup.get(key, {})

    return json_data
