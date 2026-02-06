"""Text normalization utilities for fair content comparison.

The key insight: Different extractors produce different formatting but may
capture the same underlying content. We need to normalize to compare fairly.

Example:
    Reference: "# Annual Report 2024\n\n**Lufthansa Group**"
    Candidate: "Annual Report 2024\nLufthansa Group"

    After normalization, both become: "annual report 2024 lufthansa group"
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import List, Set, Tuple


@dataclass
class NormalizedText:
    """Result of text normalization."""
    original: str
    normalized: str
    tokens: List[str]
    token_set: Set[str]
    char_count: int
    word_count: int


def normalize_to_pure_content(text: str) -> str:
    """
    Strip ALL formatting, keep only semantic content.

    This is the core normalization function that treats formatted and
    unformatted versions of the same content as equivalent.

    Examples:
        "# Annual Report 2024" → "annual report 2024"
        "**Revenue**: €35.4bn" → "revenue €35.4bn"
        "- Item 1\n- Item 2"   → "item 1 item 2"

    Args:
        text: Raw text with potential formatting

    Returns:
        Normalized lowercase text with single spaces
    """
    if not text:
        return ""

    # 1. Normalize unicode (é → e, etc.)
    text = unicodedata.normalize('NFKC', text)

    # 2. Remove HTML tags (from Landing AI's table format)
    text = re.sub(r'<[^>]+>', ' ', text)

    # 3. Remove anchor tags content
    text = re.sub(r"<a\s+id='[^']*'></a>", '', text)

    # 4. Remove figure markers
    text = re.sub(r'<::[^:]*: figure::>', '', text, flags=re.DOTALL)
    text = re.sub(r'<!-- image -->', '', text)

    # 5. Remove markdown headers
    text = re.sub(r'^#{1,6}\s*', '', text, flags=re.MULTILINE)

    # 6. Remove bold/italic markers
    text = re.sub(r'\*\*|__', '', text)  # Bold
    text = re.sub(r'(?<!\*)\*(?!\*)|(?<!_)_(?!_)', '', text)  # Italic (careful not to remove **)

    # 7. Remove code markers
    text = re.sub(r'`{1,3}', '', text)

    # 8. Remove link syntax, keep text
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)

    # 9. Remove list markers
    text = re.sub(r'^[\s]*[-*+•■]\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^[\s]*\d+[.)]\s+', '', text, flags=re.MULTILINE)

    # 10. Remove blockquote markers
    text = re.sub(r'^>\s*', '', text, flags=re.MULTILINE)

    # 11. Remove table pipes
    text = re.sub(r'\|', ' ', text)

    # 12. Remove horizontal rules
    text = re.sub(r'^[-*_]{3,}\s*$', '', text, flags=re.MULTILINE)

    # 13. Remove table separator rows (|---|---|)
    text = re.sub(r'^[\s|:-]+$', '', text, flags=re.MULTILINE)

    # 14. Normalize whitespace
    text = re.sub(r'\s+', ' ', text)

    # 15. Lowercase
    text = text.lower().strip()

    return text


def normalize_for_comparison(text: str) -> NormalizedText:
    """
    Full normalization with metadata for comparison.

    Args:
        text: Raw text

    Returns:
        NormalizedText with all comparison-ready data
    """
    original = text or ""
    normalized = normalize_to_pure_content(original)
    tokens = normalized.split() if normalized else []

    return NormalizedText(
        original=original,
        normalized=normalized,
        tokens=tokens,
        token_set=set(tokens),
        char_count=len(normalized.replace(' ', '')),
        word_count=len(tokens)
    )


def normalize_number(value: str) -> str:
    """
    Normalize numeric values for comparison.

    Handles:
    - Currency symbols: €, $, £
    - Thousands separators: 1,234 → 1234
    - Decimal formats: 1.234,56 (EU) vs 1,234.56 (US)
    - Percentage: 10% → 10
    - Abbreviations: 35.4bn → 35400000000

    Args:
        value: String that might be a number

    Returns:
        Normalized number string, or original if not a number
    """
    if not value:
        return ""

    original = value.strip().lower()

    # Remove currency symbols
    cleaned = re.sub(r'[€$£¥]', '', original)

    # Remove percentage
    cleaned = re.sub(r'%', '', cleaned)

    # Remove spaces
    cleaned = cleaned.replace(' ', '')

    # Handle abbreviations (bn, m, k)
    multiplier = 1
    if cleaned.endswith('bn') or cleaned.endswith('billion'):
        multiplier = 1_000_000_000
        cleaned = re.sub(r'(bn|billion)$', '', cleaned)
    elif cleaned.endswith('m') or cleaned.endswith('million'):
        multiplier = 1_000_000
        cleaned = re.sub(r'(m|million)$', '', cleaned)
    elif cleaned.endswith('k') or cleaned.endswith('thousand'):
        multiplier = 1_000
        cleaned = re.sub(r'(k|thousand)$', '', cleaned)

    # Try to parse as number
    try:
        # Handle European format (1.234,56)
        if ',' in cleaned and '.' in cleaned:
            if cleaned.rfind(',') > cleaned.rfind('.'):
                # European: 1.234,56
                cleaned = cleaned.replace('.', '').replace(',', '.')
            else:
                # US: 1,234.56
                cleaned = cleaned.replace(',', '')
        elif ',' in cleaned:
            # Could be thousands (1,234) or decimal (1,5)
            parts = cleaned.split(',')
            if len(parts) == 2 and len(parts[1]) <= 2:
                # Likely decimal
                cleaned = cleaned.replace(',', '.')
            else:
                # Likely thousands
                cleaned = cleaned.replace(',', '')

        num = float(cleaned) * multiplier

        # Return as integer if whole number
        if num == int(num):
            return str(int(num))
        return f"{num:.6f}".rstrip('0').rstrip('.')

    except ValueError:
        return original


def extract_words(text: str) -> List[str]:
    """Extract word tokens from text."""
    normalized = normalize_to_pure_content(text)
    return normalized.split() if normalized else []


def extract_numbers(text: str) -> List[str]:
    """Extract and normalize all numbers from text."""
    # Find number-like patterns
    pattern = r'[-+]?[\d.,]+(?:\s*(?:bn|billion|m|million|k|thousand|%|€|$|£))?'
    matches = re.findall(pattern, text, re.IGNORECASE)

    normalized = []
    for match in matches:
        norm = normalize_number(match)
        if norm and any(c.isdigit() for c in norm):
            normalized.append(norm)

    return normalized


def tokenize_for_sequence(text: str) -> List[str]:
    """
    Tokenize text preserving order for sequence comparison.

    Unlike normalize_to_pure_content which returns a string,
    this returns tokens suitable for sequence matching algorithms.
    """
    normalized = normalize_to_pure_content(text)

    # Split on whitespace but keep meaningful punctuation with words
    tokens = []
    for word in normalized.split():
        # Strip surrounding punctuation but keep internal
        word = word.strip('.,;:!?()[]{}')
        if word:
            tokens.append(word)

    return tokens


def calculate_char_overlap(text1: str, text2: str) -> Tuple[int, int, int]:
    """
    Calculate character-level overlap between two texts.

    Returns:
        Tuple of (overlap_count, text1_chars, text2_chars)
    """
    norm1 = normalize_to_pure_content(text1).replace(' ', '')
    norm2 = normalize_to_pure_content(text2).replace(' ', '')

    chars1 = set(norm1)
    chars2 = set(norm2)

    overlap = len(chars1 & chars2)

    return overlap, len(chars1), len(chars2)
