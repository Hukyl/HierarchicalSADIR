import logging
from typing import Any, Literal

from langchain_community.embeddings import OpenVINOEmbeddings

try:
    from optimum.intel import OVModelForFeatureExtraction  # type: ignore
    from transformers import AutoTokenizer
except ImportError:
    print(
        "optimum.intel and transformers are not installed. Please install them to use NPU inference."
    )
    exit(1)

logger = logging.getLogger(__name__)


def convert_model_to_ov(model_name: str, output_dir: str):
    # Convert on-the-fly and save
    model = OVModelForFeatureExtraction.from_pretrained(
        model_name,
        export=True,  # This triggers the conversion
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Save the converted model
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)


class PaddedOpenVINOEmbeddings(OpenVINOEmbeddings):
    """Wrapper that handles variable batch sizes with padding."""

    def __init__(self, target_batch_size: int = 100, **kwargs):
        super().__init__(**kwargs)
        setattr(self, "_target_batch_size", target_batch_size)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents with automatic padding for variable batch sizes."""

        actual_batch_size = len(texts)
        target_batch_size = getattr(self, "_target_batch_size", 100)

        # Calculate the next multiple of target_batch_size
        remainder = actual_batch_size % target_batch_size

        if remainder != 0:
            # Pad to the next multiple of target_batch_size
            padding_needed = target_batch_size - remainder

            # Add dummy texts (empty or minimal text)
            padded_texts = texts + [""] * padding_needed

            # Get embeddings for padded batch
            all_embeddings = super().embed_documents(padded_texts)

            # Return only the real embeddings (exclude padding)
            return all_embeddings[:actual_batch_size]

        else:
            # Already a multiple of target_batch_size, no padding needed
            return super().embed_documents(texts)


def create_embeddings(
    model_path: str,
    model_max_seq_length: int,
    device: Literal["CPU", "NPU"] = "NPU",
    *,
    encode_kwargs: dict[str, Any] | None = None,
) -> PaddedOpenVINOEmbeddings:
    model_kwargs = {
        "device": device,
        "compile": False,  # Disable auto-compile to allow reshaping
    }
    encode_kwargs = {
        "batch_size": 1,  # NPU typically works best with batch_size=1
    } | (encode_kwargs or {})

    # Initialize the embeddings
    ov_embeddings = PaddedOpenVINOEmbeddings(
        target_batch_size=encode_kwargs["batch_size"],
        model_name_or_path=model_path,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs,
    )

    # Reshape for NPU (if needed)
    # Note: This step may be necessary depending on your NPU driver version
    try:
        ov_embeddings.ov_model.reshape(
            encode_kwargs["batch_size"], model_max_seq_length
        )
        ov_embeddings.ov_model.compile()
    except Exception as e:
        logger.warning(f"Reshaping not required or failed: {e}")
        # Model will compile on first inference

    return ov_embeddings
