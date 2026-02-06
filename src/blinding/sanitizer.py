"""Content sanitization to remove identifying patterns."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

import structlog

logger = structlog.get_logger()


class ContentSanitizer:
    """Remove or mask patterns that could identify the extraction source."""

    # Patterns that might identify the extractor
    IDENTIFYING_PATTERNS = [
        # API/model names
        (r"\b(GPT-?4o?|gpt-?4o?)\b", "[MODEL]"),
        (r"\b(Gemini|gemini)\s*(Pro|Flash|1\.5|2\.0)?\b", "[MODEL]"),
        (r"\b(Claude|claude)\b", "[MODEL]"),
        (r"\b(OpenAI|openai)\b", "[PROVIDER]"),
        (r"\b(Google|google)\s*(AI|Cloud)?\b", "[PROVIDER]"),
        (r"\b(Anthropic|anthropic)\b", "[PROVIDER]"),

        # OCR tool names
        (r"\b(PyMuPDF|pymupdf|fitz)\b", "[OCR_TOOL]"),
        (r"\b(Tesseract|tesseract)\b", "[OCR_TOOL]"),
        (r"\b(Docling|docling)\b", "[OCR_TOOL]"),
        (r"\b(PaddleOCR|paddleocr)\b", "[OCR_TOOL]"),
        (r"\b(LlamaParse|llama.?parse)\b", "[OCR_TOOL]"),
        (r"\b(Landing\s*AI|landingai)\b", "[OCR_TOOL]"),

        # Confidence/debug info that might be tool-specific
        (r"confidence:\s*[\d.]+", ""),
        (r"ocr_confidence:\s*[\d.]+", ""),
        (r"\[DEBUG\].*?\n", ""),
        (r"\[INFO\].*?\n", ""),

        # Tool-specific markers
        (r"<!--.*?-->", ""),  # HTML comments
        (r"<ocr_result>.*?</ocr_result>", ""),

        # API response artifacts
        (r'"model":\s*"[^"]*"', ""),
        (r'"provider":\s*"[^"]*"', ""),
    ]

    # Patterns to normalize for fair comparison
    NORMALIZATION_PATTERNS = [
        # Multiple spaces to single space
        (r"[ \t]+", " "),
        # Multiple newlines to double newline
        (r"\n{3,}", "\n\n"),
        # Trailing whitespace
        (r"[ \t]+$", ""),
        # Leading whitespace on lines (but preserve indentation structure)
        # (r"^[ \t]+", ""),  # Commented out - may affect code/table formatting
    ]

    def __init__(self, aggressive: bool = False):
        """
        Initialize sanitizer.

        Args:
            aggressive: If True, apply more aggressive sanitization
        """
        self.aggressive = aggressive

    def sanitize(self, text: Optional[str]) -> str:
        """
        Sanitize text to remove identifying patterns.

        Args:
            text: Text to sanitize

        Returns:
            Sanitized text
        """
        if not text:
            return ""

        result = text

        # Remove identifying patterns
        for pattern, replacement in self.IDENTIFYING_PATTERNS:
            result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)

        # Apply normalization
        for pattern, replacement in self.NORMALIZATION_PATTERNS:
            result = re.sub(pattern, replacement, result, flags=re.MULTILINE)

        if self.aggressive:
            result = self._aggressive_sanitize(result)

        return result.strip()

    def _aggressive_sanitize(self, text: str) -> str:
        """Apply aggressive sanitization."""
        # Remove any remaining tool-specific formatting
        result = text

        # Remove markdown code blocks that might contain tool info
        result = re.sub(r"```[a-z]*\n.*?```", "[CODE_BLOCK]", result, flags=re.DOTALL)

        # Remove JSON-like structures
        result = re.sub(r"\{[^{}]*\}", "[JSON]", result)

        return result

    def verify_clean(self, text: str) -> tuple[bool, list[str]]:
        """
        Verify that text doesn't contain identifying patterns.

        Args:
            text: Text to verify

        Returns:
            Tuple of (is_clean, list of found patterns)
        """
        found_patterns: list[str] = []

        # Check for common tool names
        tool_patterns = [
            r"\bgpt\b",
            r"\bgemini\b",
            r"\bopenai\b",
            r"\bgoogle\b",
            r"\bpymupdf\b",
            r"\btesseract\b",
            r"\bdocling\b",
            r"\bpaddleocr\b",
            r"\bllamaparse\b",
            r"\blanding\s*ai\b",
        ]

        for pattern in tool_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                found_patterns.append(pattern)

        return len(found_patterns) == 0, found_patterns


def verify_anonymized_directory(directory: Path) -> Dict[str, List[str]]:
    """
    Verify all files in a directory are properly anonymized.

    Args:
        directory: Directory to check

    Returns:
        Dict mapping file paths to found patterns (empty if clean)
    """
    sanitizer = ContentSanitizer()
    results: Dict[str, List[str]] = {}

    for file_path in Path(directory).rglob("*"):
        if file_path.is_file() and file_path.suffix in [".txt", ".md", ".json"]:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            is_clean, found = sanitizer.verify_clean(content)
            if not is_clean:
                results[str(file_path)] = found

    return results
