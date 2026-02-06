"""Custom exceptions for OCR Benchmark."""

from typing import Optional


class OCRBenchmarkError(Exception):
    """Base exception for OCR Benchmark."""
    pass


class ExtractionError(OCRBenchmarkError):
    """Error during text extraction."""

    def __init__(
        self,
        message: str,
        extractor_id: str,
        page_number: Optional[int] = None,
        recoverable: bool = True,
        retry_count: int = 0,
    ):
        super().__init__(message)
        self.extractor_id = extractor_id
        self.page_number = page_number
        self.recoverable = recoverable
        self.retry_count = retry_count


class TimeoutError(ExtractionError):
    """Extraction timed out."""

    def __init__(self, extractor_id: str, timeout_seconds: float, page_number: Optional[int] = None):
        super().__init__(
            f"Extraction timed out after {timeout_seconds}s",
            extractor_id=extractor_id,
            page_number=page_number,
            recoverable=True,
        )
        self.timeout_seconds = timeout_seconds


class RateLimitError(ExtractionError):
    """API rate limit exceeded."""

    def __init__(self, extractor_id: str, retry_after: Optional[float] = None):
        super().__init__(
            f"Rate limit exceeded" + (f", retry after {retry_after}s" if retry_after else ""),
            extractor_id=extractor_id,
            recoverable=True,
        )
        self.retry_after = retry_after


class APIError(ExtractionError):
    """API returned an error."""

    def __init__(self, extractor_id: str, status_code: Optional[int], message: str):
        super().__init__(
            f"API error ({status_code}): {message}",
            extractor_id=extractor_id,
            recoverable=status_code is None or status_code >= 500,
        )
        self.status_code = status_code


class ParseError(ExtractionError):
    """Failed to parse extraction output."""

    def __init__(self, extractor_id: str, message: str, page_number: Optional[int] = None):
        super().__init__(
            f"Parse error: {message}",
            extractor_id=extractor_id,
            page_number=page_number,
            recoverable=False,
        )


class OutOfMemoryError(ExtractionError):
    """Out of memory error (GPU or system)."""

    def __init__(self, extractor_id: str, memory_type: str = "GPU"):
        super().__init__(
            f"{memory_type} out of memory",
            extractor_id=extractor_id,
            recoverable=True,
        )
        self.memory_type = memory_type


class JudgingError(OCRBenchmarkError):
    """Error during LLM judging."""

    def __init__(
        self,
        message: str,
        judge_id: str,
        anon_id: Optional[str] = None,
        page_number: Optional[int] = None,
    ):
        super().__init__(message)
        self.judge_id = judge_id
        self.anon_id = anon_id
        self.page_number = page_number


class ConfigurationError(OCRBenchmarkError):
    """Invalid configuration."""
    pass


class CheckpointError(OCRBenchmarkError):
    """Error with checkpoint save/load."""
    pass


class BlindingError(OCRBenchmarkError):
    """Error in anonymization/blinding process."""
    pass


class PageAlignmentError(OCRBenchmarkError):
    """Failed to align pages between extractors."""

    def __init__(self, extractor_id: str, expected_pages: int, actual_pages: int):
        super().__init__(
            f"Page alignment failed for {extractor_id}: expected {expected_pages}, got {actual_pages}"
        )
        self.extractor_id = extractor_id
        self.expected_pages = expected_pages
        self.actual_pages = actual_pages
