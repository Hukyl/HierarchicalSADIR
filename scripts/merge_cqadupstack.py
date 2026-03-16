#!/usr/bin/env python3
"""
Merge CQADupstack subforums into a single unified dataset.

This script combines all 12 CQADupstack subforums into one dataset,
prefixing document and query IDs with the subforum name to avoid collisions.

Usage:
    cd code
    python scripts/merge_cqadupstack.py

Output structure:
    beir_datasets/datasets/cqadupstack_merged/
    ├── corpus.jsonl      # All documents with prefixed IDs
    ├── queries.jsonl     # All queries with prefixed IDs
    └── qrels/
        └── test.tsv      # Combined relevance judgments
"""

import argparse
import json
from pathlib import Path

# Paths (relative to code/ directory)
SCRIPT_DIR = Path(__file__).parent
CODE_DIR = SCRIPT_DIR.parent
DEFAULT_DATASETS_DIR = CODE_DIR / "beir_datasets" / "datasets"
DEFAULT_OUTPUT_NAME = "cqadupstack_merged"

SUBFORUMS = [
    "android", "english", "gaming", "gis", "mathematica", "physics",
    "programmers", "stats", "tex", "unix", "webmasters", "wordpress"
]


def merge_corpus(source_dir: Path, output_dir: Path) -> int:
    """Merge all corpus files, prefixing IDs with subforum name."""
    output_path = output_dir / "corpus.jsonl"
    total_docs = 0

    with open(output_path, "w") as out_f:
        for subforum in SUBFORUMS:
            corpus_path = source_dir / subforum / "corpus.jsonl"
            count = 0

            with open(corpus_path) as in_f:
                for line in in_f:
                    doc = json.loads(line)
                    # Prefix ID with subforum
                    doc["_id"] = f"{subforum}_{doc['_id']}"
                    # Add subforum to metadata
                    if "metadata" not in doc:
                        doc["metadata"] = {}
                    doc["metadata"]["subforum"] = subforum
                    out_f.write(json.dumps(doc) + "\n")
                    count += 1

            print(f"  {subforum}: {count} documents")
            total_docs += count

    print(f"Total corpus: {total_docs} documents")
    return total_docs


def merge_queries(source_dir: Path, output_dir: Path) -> int:
    """Merge all query files, prefixing IDs with subforum name."""
    output_path = output_dir / "queries.jsonl"
    total_queries = 0
    seen_query_ids = set()

    # First, collect all query IDs that have relevance judgments
    query_ids_with_qrels = {}
    for subforum in SUBFORUMS:
        qrels_path = source_dir / subforum / "qrels" / "test.tsv"
        with open(qrels_path) as f:
            next(f)  # Skip header
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    query_id = parts[0]
                    query_ids_with_qrels.setdefault(subforum, set()).add(query_id)

    with open(output_path, "w") as out_f:
        for subforum in SUBFORUMS:
            queries_path = source_dir / subforum / "queries.jsonl"
            needed_ids = query_ids_with_qrels.get(subforum, set())
            count = 0

            with open(queries_path) as in_f:
                for line in in_f:
                    query = json.loads(line)
                    original_id = query["_id"]

                    # Only include queries that have relevance judgments
                    if original_id not in needed_ids:
                        continue

                    new_id = f"{subforum}_{original_id}"
                    if new_id in seen_query_ids:
                        continue
                    seen_query_ids.add(new_id)

                    # Prefix ID with subforum
                    query["_id"] = new_id
                    # Simplify metadata - just keep text and subforum
                    query["metadata"] = {"subforum": subforum}
                    out_f.write(json.dumps(query) + "\n")
                    count += 1

            print(f"  {subforum}: {count} queries")
            total_queries += count

    print(f"Total queries: {total_queries}")
    return total_queries


def merge_qrels(source_dir: Path, output_dir: Path) -> int:
    """Merge all qrels files, updating IDs with subforum prefix."""
    qrels_dir = output_dir / "qrels"
    qrels_dir.mkdir(exist_ok=True)
    output_path = qrels_dir / "test.tsv"
    total_qrels = 0

    with open(output_path, "w") as out_f:
        out_f.write("query-id\tcorpus-id\tscore\n")

        for subforum in SUBFORUMS:
            qrels_path = source_dir / subforum / "qrels" / "test.tsv"
            count = 0

            with open(qrels_path) as in_f:
                next(in_f)  # Skip header
                for line in in_f:
                    parts = line.strip().split("\t")
                    if len(parts) >= 3:
                        query_id, corpus_id, score = parts[0], parts[1], parts[2]
                        # Prefix both IDs with subforum
                        out_f.write(f"{subforum}_{query_id}\t{subforum}_{corpus_id}\t{score}\n")
                        count += 1

            print(f"  {subforum}: {count} qrels")
            total_qrels += count

    print(f"Total qrels: {total_qrels}")
    return total_qrels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets-dir",
        default=str(DEFAULT_DATASETS_DIR),
        help="Path to the datasets directory containing cqadupstack/",
    )
    parser.add_argument(
        "--output-name",
        default=DEFAULT_OUTPUT_NAME,
        help="Name for the merged output directory",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets_dir = Path(args.datasets_dir)
    source_dir = datasets_dir / "cqadupstack"
    output_dir = datasets_dir / args.output_name

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Merging CQADupstack subforums...\n")

    print("Merging corpus...")
    merge_corpus(source_dir, output_dir)
    print()

    print("Merging queries (only those with relevance judgments)...")
    merge_queries(source_dir, output_dir)
    print()

    print("Merging qrels...")
    merge_qrels(source_dir, output_dir)
    print()

    print("Done! Merged dataset created in:", output_dir)


if __name__ == "__main__":
    main()
