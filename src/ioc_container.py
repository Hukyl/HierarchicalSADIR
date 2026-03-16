from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from nipyco.ioc import once
from transformers import AutoTokenizer

from . import settings
from .notifications.email import EmailNotificationService
from .search.flat import (
    ClusterIsotropySearch,
    SequentialVectorSearch,
    WhiteningSequentialSearch,
)
from .search.hierarchical_search import (
    HierarchicalVectorSearch,
    IDecorrelateFromCentroid,
)
from .search.hierarchical_search.clustering import (
    DBSCANClustering,
    HDBSCANClustering,
    IClusteringAlgorithm,
    KMeansClustering,
    sqrt_heuristic,
)
from .search.hierarchical_search.decorrelations import PCAWhitening
from .search.hierarchical_search.dim_reduction import (
    IDimensionalityReducer,
    PCAReducer,
    TSNEReducer,
    UMAPReducer,
)
from .search.hierarchical_search.dim_reduction_wrapper import ClusteringWithDimReduction
from .vector_stores.flat import FlatVectorStore
from .vector_stores.max_p import (
    DocumentByTokenChunker,
    ITokenizer,
    MaxPVectorStore,
)


@once
def huggingface_biencoder() -> tuple[Embeddings, ITokenizer, DocumentByTokenChunker]:
    # 'google/bert_uncased_L-2_H-128_A-2' -> 2 layers, 2 attention heads, 128 dims
    # 'google/bert_uncased_L-4_H-256_A-4' -> 4 layers, 4 attention heads, 256 dims
    # 'google/bert_uncased_L-12_H-768_A-12' -> 12 layers, 12 attention heads, 768 dims
    # "sentence-transformers/all-MiniLM-L6-v2" -> 384 dimensions
    # "Xuandong/HPD-MiniLM-F128" -> 128 dimensions, No MRL, large English training corpus
    # ! Remember to cite zhao2022compressing paper if using Xuandong/HPD-MiniLM-F128 model
    model_path = "Xuandong/HPD-MiniLM-F128"

    embeddings = HuggingFaceEmbeddings(
        model_name=model_path,
        encode_kwargs={"normalize_embeddings": True},  #  "mean_pooling": True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    def tokenizer_factory() -> ITokenizer:
        return AutoTokenizer.from_pretrained(model_path)

    return (
        embeddings,
        tokenizer,
        DocumentByTokenChunker(
            tokenizer_factory=tokenizer_factory,
            max_tokens_per_chunk=512,
        ),
    )


@once
def openvino_biencoder() -> tuple[Embeddings, ITokenizer, DocumentByTokenChunker]:
    from .embeddings.npu_inference import create_embeddings as npu_create_embeddings

    model_path = "./ov_models/google/bert_uncased_L-2_H-128_A-2"

    embeddings = npu_create_embeddings(
        model_path=model_path,
        model_max_seq_length=512,
        device="NPU",
        encode_kwargs={
            "normalize_embeddings": True,
            "mean_pooling": True,
            "batch_size": 8,
        },
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    def tokenizer_factory() -> ITokenizer:
        return AutoTokenizer.from_pretrained(model_path)

    return (
        embeddings,
        tokenizer,
        DocumentByTokenChunker(
            max_tokens_per_chunk=512,
            tokenizer_factory=tokenizer_factory,
        ),
    )


@once
def kmeans_clustering() -> IClusteringAlgorithm:
    return KMeansClustering(
        cluster_number_heuristic=sqrt_heuristic,
        random_state=42,
        n_init=10,
    )


@once
def hdbscan_clustering() -> IClusteringAlgorithm:
    # Heuristic: for R^p spaces, use 2*p as the min_cluster_size
    min_cluster_size = 2 * 128

    return HDBSCANClustering(
        min_cluster_size=min_cluster_size,
        min_samples=None,
        cluster_selection_epsilon=0.0,
        metric="euclidean",
    )


@once
def dbscan_clustering() -> IClusteringAlgorithm:
    # Heuristic: for R^p spaces, use reasonable eps and min_samples
    # eps: typical distance threshold, adjusted for normalized embeddings
    # min_samples: minimum points to form a cluster
    return DBSCANClustering(
        eps=0.5,
        min_samples=5,
        metric="euclidean",
    )


@once
def pca_reducer() -> IDimensionalityReducer:
    return PCAReducer(n_components=128)


@once
def tsne_reducer() -> IDimensionalityReducer:
    return TSNEReducer(n_components=3)


@once
def umap_reducer() -> IDimensionalityReducer:
    return UMAPReducer(n_components=15)


@once
def clustering_with_dim_reduction(
    reducer: IDimensionalityReducer,
    clusterer: IClusteringAlgorithm,
) -> IClusteringAlgorithm:
    return ClusteringWithDimReduction(reducer=reducer, clusterer=clusterer)


@once
def hierarchical_vector_search(
    decorrelation_fn: IDecorrelateFromCentroid,
    clustering_algorithm: IClusteringAlgorithm,
) -> HierarchicalVectorSearch:
    return HierarchicalVectorSearch(
        decorrelate_from_centroid=decorrelation_fn,
        clustering_algorithm=clustering_algorithm,
    )


@once
def sequential_vector_search() -> SequentialVectorSearch:
    return SequentialVectorSearch()


@once
def max_p_hierarchical_vector_search(
    decorrelation_fn: IDecorrelateFromCentroid,
    clustering_algorithm: IClusteringAlgorithm,
    chunk_max_workers: int | None = None,
) -> MaxPVectorStore:
    embeddings, _, chunker = huggingface_biencoder()
    return MaxPVectorStore(
        embeddings=embeddings,
        chunker=chunker,
        vector_search=hierarchical_vector_search(
            decorrelation_fn=decorrelation_fn,
            clustering_algorithm=clustering_algorithm,
        ),
        chunk_max_workers=chunk_max_workers,
    )


@once
def max_p_sequential_vector_store(
    chunk_max_workers: int | None = None,
) -> MaxPVectorStore:
    embeddings, _, chunker = huggingface_biencoder()
    return MaxPVectorStore(
        embeddings=embeddings,
        chunker=chunker,
        vector_search=sequential_vector_search(),
        chunk_max_workers=chunk_max_workers,
    )


@once
def flat_sequential_vector_store() -> FlatVectorStore:
    embeddings, _, _ = huggingface_biencoder()
    return FlatVectorStore(
        embeddings=embeddings,
        vector_search=sequential_vector_search(),
    )


@once
def flat_hierarchical_vector_store(
    decorrelation_fn: IDecorrelateFromCentroid,
    clustering_algorithm: IClusteringAlgorithm,
) -> FlatVectorStore:
    embeddings, _, _ = huggingface_biencoder()
    return FlatVectorStore(
        embeddings=embeddings,
        vector_search=hierarchical_vector_search(
            decorrelation_fn=decorrelation_fn,
            clustering_algorithm=clustering_algorithm,
        ),
    )


def max_p_whitening_vector_store(
    k_ratio: float = 1.0,
    chunk_max_workers: int | None = None,
) -> MaxPVectorStore:
    embeddings, _, chunker = huggingface_biencoder()
    return MaxPVectorStore(
        embeddings=embeddings,
        chunker=chunker,
        vector_search=WhiteningSequentialSearch(PCAWhitening(k_ratio=k_ratio)),
        chunk_max_workers=chunk_max_workers,
    )


def flat_whitening_vector_store(k_ratio: float = 1.0) -> FlatVectorStore:
    embeddings, _, _ = huggingface_biencoder()
    return FlatVectorStore(
        embeddings=embeddings,
        vector_search=WhiteningSequentialSearch(PCAWhitening(k_ratio=k_ratio)),
    )


def flat_cluster_isotropy_vector_store(n_clusters: int, n_pc: int) -> FlatVectorStore:
    embeddings, _, _ = huggingface_biencoder()
    return FlatVectorStore(
        embeddings=embeddings,
        vector_search=ClusterIsotropySearch(n_clusters=n_clusters, n_pc=n_pc),
    )


def max_p_cluster_isotropy_vector_store(
    n_clusters: int,
    n_pc: int,
    chunk_max_workers: int | None = None,
) -> MaxPVectorStore:
    embeddings, _, chunker = huggingface_biencoder()
    return MaxPVectorStore(
        embeddings=embeddings,
        chunker=chunker,
        vector_search=ClusterIsotropySearch(n_clusters=n_clusters, n_pc=n_pc),
        chunk_max_workers=chunk_max_workers,
    )


@once
def email_notification_service() -> EmailNotificationService:
    return EmailNotificationService(
        enabled=settings.EMAIL_NOTIFICATIONS_ENABLED,
        smtp_host=settings.EMAIL_SMTP_HOST,
        smtp_port=settings.EMAIL_SMTP_PORT,
        sender=settings.EMAIL_SENDER,
        password=settings.EMAIL_PASSWORD,
        recipient=settings.EMAIL_RECIPIENT,
    )
