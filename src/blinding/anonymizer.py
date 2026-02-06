"""Anonymization and blinding for unbiased LLM evaluation."""

from __future__ import annotations

import json
import os
import secrets
import string
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import structlog

from ..models.extraction import FullExtractionResult, PageExtraction
from .sanitizer import ContentSanitizer
from .page_splitter import PageSplitter

logger = structlog.get_logger()


@dataclass
class AnonymizedExtraction:
    """Anonymized extraction result."""
    anon_id: str
    document_name: str
    pages: list[PageExtraction]
    page_alignment_method: str
    page_alignment_confidence: float

    def to_dict(self) -> dict:
        return {
            "anon_id": self.anon_id,
            "document_name": self.document_name,
            "pages": [p.to_dict() for p in self.pages],
            "page_alignment_method": self.page_alignment_method,
            "page_alignment_confidence": self.page_alignment_confidence,
        }


@dataclass
class BlindingMapping:
    """Mapping between anonymous IDs and extractor IDs."""
    run_id: str
    created_at: datetime = field(default_factory=datetime.now)
    mappings: dict[str, str] = field(default_factory=dict)  # anon_id -> extractor_id

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "created_at": self.created_at.isoformat(),
            "mappings": self.mappings,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BlindingMapping":
        data = data.copy()
        if isinstance(data.get("created_at"), str):
            data["created_at"] = datetime.fromisoformat(data["created_at"])
        return cls(**data)


class BlindingManager:
    """Manage anonymization of extraction results for blind evaluation."""

    def __init__(
        self,
        output_dir: Path,
        encryption_key: Optional[str] = None,
        reference_pages: Optional[list[str]] = None,
    ):
        """
        Initialize blinding manager.

        Args:
            output_dir: Directory to store anonymized results
            encryption_key: Optional key for encrypting the mapping file
            reference_pages: Optional reference pages for alignment
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.encryption_key = encryption_key or os.environ.get("BENCHMARK_ENCRYPTION_KEY")
        self.sanitizer = ContentSanitizer()
        self.page_splitter = PageSplitter(reference_pages)

        self._mapping: Optional[BlindingMapping] = None
        self._generated_ids: set[str] = set()

    def _generate_anon_id(self) -> str:
        """Generate a unique anonymous ID."""
        while True:
            # Generate random ID like "anon_A7X9K2"
            chars = string.ascii_uppercase + string.digits
            suffix = "".join(secrets.choice(chars) for _ in range(6))
            anon_id = f"anon_{suffix}"

            if anon_id not in self._generated_ids:
                self._generated_ids.add(anon_id)
                return anon_id

    def anonymize_all(
        self,
        extractions: dict[str, FullExtractionResult],
        run_id: str,
        expected_pages: Optional[int] = None,
    ) -> dict[str, AnonymizedExtraction]:
        """
        Anonymize all extraction results.

        Args:
            extractions: Dict mapping extractor_id to extraction result
            run_id: Unique run identifier
            expected_pages: Expected number of pages for alignment

        Returns:
            Dict mapping anon_id to anonymized extraction
        """
        self._mapping = BlindingMapping(run_id=run_id)
        anonymized: dict[str, AnonymizedExtraction] = {}

        for extractor_id, extraction in extractions.items():
            anon_id = self._generate_anon_id()
            self._mapping.mappings[anon_id] = extractor_id

            # Anonymize the extraction
            anon_extraction = self._anonymize_extraction(
                extraction,
                anon_id,
                expected_pages,
            )
            anonymized[anon_id] = anon_extraction

            logger.info(
                "Extraction anonymized",
                extractor_id=extractor_id,
                anon_id=anon_id,
                pages=len(anon_extraction.pages),
            )

        # Save the mapping
        self._save_mapping()

        # Save anonymized extractions
        self._save_anonymized(anonymized)

        return anonymized

    def _anonymize_extraction(
        self,
        extraction: FullExtractionResult,
        anon_id: str,
        expected_pages: Optional[int] = None,
    ) -> AnonymizedExtraction:
        """Anonymize a single extraction result."""
        # Get pages - either native or split
        if extraction.pages and len(extraction.pages) > 1:
            pages = extraction.pages
            alignment_method = extraction.page_alignment_method
            alignment_confidence = extraction.page_alignment_confidence
        else:
            # Need to split
            split_result = self.page_splitter.split(
                extraction.full_text or extraction.full_markdown or "",
                expected_pages,
            )
            pages = [
                PageExtraction(
                    page_number=i + 1,
                    text=self.sanitizer.sanitize(text),
                    markdown=self.sanitizer.sanitize(text) if extraction.full_markdown else None,
                )
                for i, text in enumerate(split_result.pages)
            ]
            alignment_method = split_result.method
            alignment_confidence = split_result.confidence

        # Sanitize page content
        sanitized_pages = []
        for page in pages:
            # Sanitize table content as well (cell values might contain identifiers)
            sanitized_tables = []
            for table in page.tables:
                from ..models.extraction import TableExtraction
                sanitized_tables.append(TableExtraction(
                    table_id=table.table_id,
                    page_number=table.page_number,
                    position=table.position,
                    headers=[self.sanitizer.sanitize(h) for h in table.headers],
                    rows=[[self.sanitizer.sanitize(cell) for cell in row] for row in table.rows],
                    num_rows=table.num_rows,
                    num_cols=table.num_cols,
                    markdown=self.sanitizer.sanitize(table.markdown),
                    html=self.sanitizer.sanitize(table.html) if table.html else None,
                    csv=self.sanitizer.sanitize(table.csv) if table.csv else None,
                    confidence=table.confidence,
                    has_merged_cells=table.has_merged_cells,
                    extraction_notes=table.extraction_notes,
                ))

            sanitized_pages.append(PageExtraction(
                page_number=page.page_number,
                text=self.sanitizer.sanitize(page.text),
                markdown=self.sanitizer.sanitize(page.markdown) if page.markdown else None,
                tables=sanitized_tables,  # Include sanitized tables for proper judging
                word_count=page.word_count,
                char_count=page.char_count,
            ))

        return AnonymizedExtraction(
            anon_id=anon_id,
            document_name=extraction.document_name,
            pages=sanitized_pages,
            page_alignment_method=alignment_method,
            page_alignment_confidence=alignment_confidence,
        )

    def _save_mapping(self) -> None:
        """Save the mapping file (optionally encrypted)."""
        if not self._mapping:
            return

        mapping_data = json.dumps(self._mapping.to_dict(), indent=2)

        if self.encryption_key:
            # Encrypt the mapping
            from cryptography.fernet import Fernet

            fernet = Fernet(self.encryption_key.encode())
            encrypted_data = fernet.encrypt(mapping_data.encode())

            mapping_path = self.output_dir / "mapping.json.enc"
            with open(mapping_path, "wb") as f:
                f.write(encrypted_data)
        else:
            mapping_path = self.output_dir / "mapping.json"
            with open(mapping_path, "w") as f:
                f.write(mapping_data)

        logger.info("Mapping saved", path=str(mapping_path), encrypted=bool(self.encryption_key))

    def _save_anonymized(self, anonymized: dict[str, AnonymizedExtraction]) -> None:
        """Save anonymized extractions to disk."""
        for anon_id, extraction in anonymized.items():
            anon_dir = self.output_dir / anon_id
            anon_dir.mkdir(parents=True, exist_ok=True)

            # Save full text
            full_text = "\n\n".join(p.text for p in extraction.pages if p.text)
            with open(anon_dir / "full_text.md", "w", encoding="utf-8") as f:
                f.write(full_text)

            # Save pages
            pages_dir = anon_dir / "pages"
            pages_dir.mkdir(exist_ok=True)

            for page in extraction.pages:
                page_path = pages_dir / f"page_{page.page_number:03d}.json"
                with open(page_path, "w", encoding="utf-8") as f:
                    json.dump(page.to_dict(), f, indent=2, ensure_ascii=False)


class Revealer:
    """Reveal the mapping between anonymous IDs and extractor IDs."""

    def __init__(
        self,
        mapping_path: Path,
        encryption_key: Optional[str] = None,
    ):
        """
        Initialize revealer.

        Args:
            mapping_path: Path to the mapping file
            encryption_key: Key for decrypting the mapping (if encrypted)
        """
        self.mapping_path = Path(mapping_path)
        self.encryption_key = encryption_key or os.environ.get("BENCHMARK_ENCRYPTION_KEY")
        self._mapping: Optional[BlindingMapping] = None

    def load_mapping(self) -> BlindingMapping:
        """Load and return the mapping."""
        if self._mapping:
            return self._mapping

        if self.mapping_path.suffix == ".enc":
            # Encrypted mapping
            if not self.encryption_key:
                # Try to fall back to unencrypted version
                unencrypted_path = self.mapping_path.with_suffix(".json")
                if unencrypted_path.name == "mapping.json.json":
                    # Handle the case where path is mapping.json.enc
                    unencrypted_path = self.mapping_path.parent / "mapping.json"

                if unencrypted_path.exists():
                    logger.warning(
                        "No encryption key provided, falling back to unencrypted mapping",
                        encrypted_path=str(self.mapping_path),
                        fallback_path=str(unencrypted_path),
                    )
                    with open(unencrypted_path, "r") as f:
                        data = json.load(f)
                    self._mapping = BlindingMapping.from_dict(data)
                    return self._mapping
                else:
                    raise ValueError(
                        f"Encryption key required to decrypt mapping at {self.mapping_path} "
                        f"and no unencrypted fallback found at {unencrypted_path}"
                    )

            from cryptography.fernet import Fernet

            try:
                fernet = Fernet(self.encryption_key.encode())

                with open(self.mapping_path, "rb") as f:
                    encrypted_data = f.read()

                decrypted_data = fernet.decrypt(encrypted_data).decode()
                data = json.loads(decrypted_data)
            except Exception as e:
                # Try fallback to unencrypted
                unencrypted_path = self.mapping_path.parent / "mapping.json"
                if unencrypted_path.exists():
                    logger.warning(
                        "Decryption failed, falling back to unencrypted mapping",
                        error=str(e),
                        fallback_path=str(unencrypted_path),
                    )
                    with open(unencrypted_path, "r") as f:
                        data = json.load(f)
                else:
                    raise
        else:
            # Plain JSON
            with open(self.mapping_path, "r") as f:
                data = json.load(f)

        self._mapping = BlindingMapping.from_dict(data)
        return self._mapping

    def reveal(self, anon_id: str) -> Optional[str]:
        """Reveal the extractor ID for an anonymous ID."""
        mapping = self.load_mapping()
        return mapping.mappings.get(anon_id)

    def reveal_all(self) -> dict[str, str]:
        """Reveal all mappings."""
        mapping = self.load_mapping()
        return mapping.mappings.copy()

    def get_anon_id(self, extractor_id: str) -> Optional[str]:
        """Get the anonymous ID for an extractor ID."""
        mapping = self.load_mapping()
        for anon_id, ext_id in mapping.mappings.items():
            if ext_id == extractor_id:
                return anon_id
        return None
