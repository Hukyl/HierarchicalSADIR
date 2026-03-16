import threading
from typing import Callable, Protocol


class ITokenizer(Protocol):
    def tokenize(self, text: str) -> list[str]: ...


class DocumentByTokenChunker:
    MAX_OVERFLOW_RATIO = 1.0
    MIN_OVERFLOW_RATIO = 0.95
    SMOOTHING_FACTOR = 0.5

    def __init__(
        self,
        tokenizer_factory: Callable[[], ITokenizer],
        max_tokens_per_chunk: int,
        *,
        token_overlap: int = 100,
    ):
        self.max_tokens_per_chunk = max_tokens_per_chunk
        self.token_overlap = token_overlap
        self._tokenizer_factory = tokenizer_factory
        self._thread_local = threading.local()

    def _get_tokenizer(self) -> ITokenizer:
        if not hasattr(self._thread_local, "tokenizer"):
            self._thread_local.tokenizer = self._tokenizer_factory()
        return self._thread_local.tokenizer

    @staticmethod
    def chunk_heuristic(token_count: int) -> int:
        """
        Return the approximate length of the text, when given the number of tokens.
        """
        # * 4 is a heuristic for the average number of characters per token
        return int(token_count * 4)

    def _update_estimate(self, estimate: int, overflow_ratio: float) -> int:
        # Exponential smoothing with Lerp
        target_estimate = int(estimate / overflow_ratio)
        return int(estimate + self.SMOOTHING_FACTOR * (target_estimate - estimate))

    def chunk(self, text: str) -> list[str]:
        chunks: list[str] = []
        tokenizer = self._get_tokenizer()

        # The length of the chunk, based on the heuristic.
        heuristic_chunk_length = self.chunk_heuristic(self.max_tokens_per_chunk)

        estimate = heuristic_chunk_length
        while text:
            chunk = text[:estimate]
            actual_token_count = len(tokenizer.tokenize(chunk))

            overflow_ratio = actual_token_count / self.max_tokens_per_chunk
            if overflow_ratio > self.MAX_OVERFLOW_RATIO:
                estimate = self._update_estimate(estimate, overflow_ratio)
                continue
            elif estimate >= len(text):
                chunks.append(text)
                break
            elif overflow_ratio < self.MIN_OVERFLOW_RATIO:
                estimate = self._update_estimate(estimate, overflow_ratio)
                continue

            chunks.append(chunk)
            overlap_pos = estimate - self.chunk_heuristic(self.token_overlap)
            text = text[overlap_pos:]
            # * keep `estimate` the same, as next chunk will probably be
            # * similar in length.
            # estimate = heuristic_chunk_length

        return chunks
