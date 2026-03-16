# HierarchicalSADIR

**Hierarchical Semantic Attribute Disentanglement for Information Retrieval**

A post-hoc framework that decomposes document embeddings into topic-level and nuance-level signals via clustering and per-cluster decorrelation, then scores both levels hierarchically to improve retrieval quality with compact representations.

## Overview

Semantic document search systems using compact embeddings suffer from incomplete capturing of meaning nuances: within each topic cluster, documents differ along finer-grained aspects, yet these differences are underrepresented relative to the dominant shared topic signal.

This framework addresses the problem through a three-stage pipeline:

1. **Clustering** — group document embeddings to discover dominant topic signals (KMeans, HDBSCAN, DBSCAN)
2. **Per-cluster decorrelation** — transform representations to separate the topic signal from within-topic nuance
3. **Hierarchical compound scoring** — combine global cluster-level and local within-cluster similarity using a mixing parameter `p`:
   ```
   score = p * centroid_similarity + (1 - p) * differential_similarity
   ```

Evaluation is performed on [BEIR](https://github.com/beir-cellar/beir) benchmark datasets using standard IR metrics (NDCG@K, MAP, Recall@K, Precision@K, MRR).

## Installation

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
git clone https://github.com/Hukyl/HierarchicalSADIR.git
cd HierarchicalSADIR

uv sync                    # Install dependencies
uv sync --group dev        # Include dev dependencies (plotting, testing)
```

## Usage

All commands are run from the repository root.

### Evaluation

```bash
# Run baseline and hierarchical evaluation
uv run python command.py evaluate --dataset-name scidocs

# Hyperparameter search over decorrelation functions and clustering
uv run python command.py hyperparameter_search \
    --dataset-name scidocs \
    --output-json results.json \
    --n-jobs 4

# Clustering hyperparameter search with quality metrics
uv run python command.py clustering_search \
    --dataset-name scidocs \
    --output-json clustering_results.json \
    --n-jobs 4
```

Use `--help` on any command for the full list of options.

### Analysis Scripts

```bash
# Significance testing of experiment results
uv run python scripts/analyze_significance.py --results <per_query.jsonl> find_significant

# Clustering hyperparameter analysis and visualization
uv run python scripts/analyze_clustering.py <clustering_results.json>

# Correlation between clustering quality and IR performance
uv run python scripts/analyze_correlation.py --results-json <results.json>
```

## Project Structure

```
├── command.py                          # CLI entry point
├── src/
│   ├── search/
│   │   ├── hierarchical_search/
│   │   │   ├── search.py               # HierarchicalVectorSearch
│   │   │   ├── clustering/             # KMeans, HDBSCAN, DBSCAN
│   │   │   ├── decorrelations/         # Decorrelation strategies
│   │   │   └── dim_reduction/          # PCA, UMAP, t-SNE
│   │   └── flat/                       # Baseline search strategies
│   ├── vector_stores/                  # Flat and MaxP vector stores
│   ├── evaluate/                       # BEIR evaluation + clustering metrics
│   └── analysis/                       # Result analysis utilities
├── scripts/                            # Analysis and data preparation scripts
├── pyproject.toml
└── uv.lock
```

## Running Tests

```bash
uv run python -m pytest
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
