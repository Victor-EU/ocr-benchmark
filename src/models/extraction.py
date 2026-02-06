"""Data models for extraction results."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
import json
from pathlib import Path


@dataclass
class BoundingBox:
    """Bounding box for an element on a page."""
    x0: float
    y0: float
    x1: float
    y1: float
    page_number: int

    def to_dict(self) -> dict:
        return {
            "x0": self.x0,
            "y0": self.y0,
            "x1": self.x1,
            "y1": self.y1,
            "page_number": self.page_number,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BoundingBox":
        return cls(**data)


@dataclass
class TableExtraction:
    """Extracted table with structure."""
    table_id: str
    page_number: int
    position: Optional[BoundingBox] = None

    # Table data
    headers: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    num_rows: int = 0
    num_cols: int = 0

    # Formats
    markdown: str = ""
    html: Optional[str] = None
    csv: Optional[str] = None

    # Quality
    confidence: Optional[float] = None
    has_merged_cells: bool = False
    extraction_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "table_id": self.table_id,
            "page_number": self.page_number,
            "position": self.position.to_dict() if self.position else None,
            "headers": self.headers,
            "rows": self.rows,
            "num_rows": self.num_rows,
            "num_cols": self.num_cols,
            "markdown": self.markdown,
            "html": self.html,
            "csv": self.csv,
            "confidence": self.confidence,
            "has_merged_cells": self.has_merged_cells,
            "extraction_notes": self.extraction_notes,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TableExtraction":
        data = data.copy()
        if data.get("position"):
            data["position"] = BoundingBox.from_dict(data["position"])
        return cls(**data)


@dataclass
class FigureExtraction:
    """Detected figure/image."""
    figure_id: str
    page_number: int
    position: Optional[BoundingBox] = None
    caption: Optional[str] = None
    alt_text: Optional[str] = None
    figure_type: str = "unknown"  # "chart", "image", "diagram", etc.

    def to_dict(self) -> dict:
        return {
            "figure_id": self.figure_id,
            "page_number": self.page_number,
            "position": self.position.to_dict() if self.position else None,
            "caption": self.caption,
            "alt_text": self.alt_text,
            "figure_type": self.figure_type,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FigureExtraction":
        data = data.copy()
        if data.get("position"):
            data["position"] = BoundingBox.from_dict(data["position"])
        return cls(**data)


@dataclass
class SectionExtraction:
    """Document section/heading."""
    section_id: str
    title: str
    level: int  # 1 = top level, 2 = subsection, etc.
    page_number: int
    start_position: Optional[int] = None  # Character offset in full text

    def to_dict(self) -> dict:
        return {
            "section_id": self.section_id,
            "title": self.title,
            "level": self.level,
            "page_number": self.page_number,
            "start_position": self.start_position,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SectionExtraction":
        return cls(**data)


@dataclass
class ExtractionErrorInfo:
    """Detailed extraction error."""
    error_type: str  # "timeout" | "rate_limit" | "api_error" | "parse_error" | "oom"
    error_message: str
    page_number: Optional[int] = None
    timestamp: datetime = field(default_factory=datetime.now)
    recoverable: bool = True
    retry_count: int = 0
    raw_exception: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "error_type": self.error_type,
            "error_message": self.error_message,
            "page_number": self.page_number,
            "timestamp": self.timestamp.isoformat(),
            "recoverable": self.recoverable,
            "retry_count": self.retry_count,
            "raw_exception": self.raw_exception,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ExtractionErrorInfo":
        data = data.copy()
        if isinstance(data.get("timestamp"), str):
            data["timestamp"] = datetime.fromisoformat(data["timestamp"])
        return cls(**data)


@dataclass
class PageExtraction:
    """Single page extraction result."""
    page_number: int  # 1-indexed
    text: str
    markdown: Optional[str] = None

    # Structured elements on this page
    tables: list[TableExtraction] = field(default_factory=list)
    figures: list[FigureExtraction] = field(default_factory=list)

    # Quality indicators
    confidence: Optional[float] = None
    word_count: int = 0
    char_count: int = 0

    # Position info (if available)
    bounding_boxes: Optional[list[BoundingBox]] = None

    # Errors
    error: Optional[str] = None

    # Per-page metrics
    extraction_time_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self):
        if self.word_count == 0 and self.text:
            self.word_count = len(self.text.split())
        if self.char_count == 0 and self.text:
            self.char_count = len(self.text)

    def to_dict(self) -> dict:
        return {
            "page_number": self.page_number,
            "text": self.text,
            "markdown": self.markdown,
            "tables": [t.to_dict() for t in self.tables],
            "figures": [f.to_dict() for f in self.figures],
            "confidence": self.confidence,
            "word_count": self.word_count,
            "char_count": self.char_count,
            "bounding_boxes": [b.to_dict() for b in self.bounding_boxes] if self.bounding_boxes else None,
            "error": self.error,
            "extraction_time_ms": self.extraction_time_ms,
            "estimated_cost_usd": self.estimated_cost_usd,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PageExtraction":
        data = data.copy()
        data["tables"] = [TableExtraction.from_dict(t) for t in data.get("tables", [])]
        data["figures"] = [FigureExtraction.from_dict(f) for f in data.get("figures", [])]
        if data.get("bounding_boxes"):
            data["bounding_boxes"] = [BoundingBox.from_dict(b) for b in data["bounding_boxes"]]
        # Ensure per-page metrics have defaults for backwards compatibility
        data.setdefault("extraction_time_ms", 0.0)
        data.setdefault("estimated_cost_usd", 0.0)
        data.setdefault("input_tokens", 0)
        data.setdefault("output_tokens", 0)
        return cls(**data)


@dataclass
class FullExtractionResult:
    """Complete extraction result for a document."""

    # === Identity ===
    run_id: str
    extractor_id: str
    extractor_name: str
    document_name: str
    document_path: str

    # === Full Document Output ===
    full_text: str  # Complete extracted text (UTF-8)
    full_markdown: Optional[str] = None  # Markdown format if extractor supports
    full_html: Optional[str] = None  # HTML format if extractor supports

    # === Per-Page Breakdown ===
    pages: list[PageExtraction] = field(default_factory=list)
    page_alignment_method: str = "native"  # "native" | "markers" | "formfeed" | "reference_aligned"
    page_alignment_confidence: float = 1.0  # 0.0-1.0 confidence in alignment

    # === Structured Content ===
    tables: list[TableExtraction] = field(default_factory=list)
    figures: list[FigureExtraction] = field(default_factory=list)
    sections: list[SectionExtraction] = field(default_factory=list)
    metadata_extracted: dict[str, Any] = field(default_factory=dict)

    # === Processing Info ===
    input_mode: str = "full_pdf"  # "full_pdf" | "page_images" | "batched_pages"
    total_pages: int = 0
    successful_pages: int = 0
    failed_pages: list[int] = field(default_factory=list)

    # === Timing ===
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    processing_time_ms: float = 0.0
    time_per_page_ms: float = 0.0

    # === API/Resource Usage ===
    input_tokens: int = 0
    output_tokens: int = 0
    api_calls: int = 0
    estimated_cost_usd: float = 0.0
    gpu_memory_mb: Optional[float] = None

    # === Raw Outputs ===
    raw_api_response: Optional[dict] = None
    raw_output_format: str = "text"  # "text" | "markdown" | "json" | "html"

    # === Errors & Warnings ===
    errors: list[ExtractionErrorInfo] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    success_rate: float = 1.0

    def __post_init__(self):
        if self.pages and self.total_pages == 0:
            self.total_pages = len(self.pages)
        if self.pages and self.successful_pages == 0:
            self.successful_pages = sum(1 for p in self.pages if not p.error)
        if self.total_pages > 0:
            self.success_rate = self.successful_pages / self.total_pages
        if self.processing_time_ms > 0 and self.total_pages > 0:
            self.time_per_page_ms = self.processing_time_ms / self.total_pages

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "extractor_id": self.extractor_id,
            "extractor_name": self.extractor_name,
            "document_name": self.document_name,
            "document_path": self.document_path,
            "full_text": self.full_text,
            "full_markdown": self.full_markdown,
            "full_html": self.full_html,
            "pages": [p.to_dict() for p in self.pages],
            "page_alignment_method": self.page_alignment_method,
            "page_alignment_confidence": self.page_alignment_confidence,
            "tables": [t.to_dict() for t in self.tables],
            "figures": [f.to_dict() for f in self.figures],
            "sections": [s.to_dict() for s in self.sections],
            "metadata_extracted": self.metadata_extracted,
            "input_mode": self.input_mode,
            "total_pages": self.total_pages,
            "successful_pages": self.successful_pages,
            "failed_pages": self.failed_pages,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "processing_time_ms": self.processing_time_ms,
            "time_per_page_ms": self.time_per_page_ms,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "api_calls": self.api_calls,
            "estimated_cost_usd": self.estimated_cost_usd,
            "gpu_memory_mb": self.gpu_memory_mb,
            "raw_api_response": self.raw_api_response,
            "raw_output_format": self.raw_output_format,
            "errors": [e.to_dict() for e in self.errors],
            "warnings": self.warnings,
            "success_rate": self.success_rate,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FullExtractionResult":
        data = data.copy()
        data["pages"] = [PageExtraction.from_dict(p) for p in data.get("pages", [])]
        data["tables"] = [TableExtraction.from_dict(t) for t in data.get("tables", [])]
        data["figures"] = [FigureExtraction.from_dict(f) for f in data.get("figures", [])]
        data["sections"] = [SectionExtraction.from_dict(s) for s in data.get("sections", [])]
        data["errors"] = [ExtractionErrorInfo.from_dict(e) for e in data.get("errors", [])]
        if data.get("started_at"):
            data["started_at"] = datetime.fromisoformat(data["started_at"])
        if data.get("completed_at"):
            data["completed_at"] = datetime.fromisoformat(data["completed_at"])
        return cls(**data)

    def save(self, path: Path) -> None:
        """Save extraction result to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: Path) -> "FullExtractionResult":
        """Load extraction result from JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
