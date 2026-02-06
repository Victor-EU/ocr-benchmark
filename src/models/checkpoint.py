"""Checkpoint state for resumable runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional
import json
from pathlib import Path


@dataclass
class CheckpointState:
    """Checkpoint for resumable extraction runs."""
    run_id: str
    phase: str  # "extraction" | "anonymization" | "judging" | "scoring"

    # Extraction progress
    extractors_completed: list[str] = field(default_factory=list)
    extractors_in_progress: Optional[str] = None
    current_page: int = 0

    # Judging progress
    judgments_completed: dict[str, list[int]] = field(default_factory=dict)  # anon_id -> [page_numbers]

    # Timestamps
    checkpoint_time: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    estimated_completion: Optional[datetime] = None

    # Error tracking
    last_error: Optional[str] = None
    retry_count: int = 0

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "phase": self.phase,
            "extractors_completed": self.extractors_completed,
            "extractors_in_progress": self.extractors_in_progress,
            "current_page": self.current_page,
            "judgments_completed": self.judgments_completed,
            "checkpoint_time": self.checkpoint_time.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "estimated_completion": self.estimated_completion.isoformat() if self.estimated_completion else None,
            "last_error": self.last_error,
            "retry_count": self.retry_count,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CheckpointState":
        data = data.copy()
        if isinstance(data.get("checkpoint_time"), str):
            data["checkpoint_time"] = datetime.fromisoformat(data["checkpoint_time"])
        if data.get("started_at") and isinstance(data["started_at"], str):
            data["started_at"] = datetime.fromisoformat(data["started_at"])
        if data.get("estimated_completion") and isinstance(data["estimated_completion"], str):
            data["estimated_completion"] = datetime.fromisoformat(data["estimated_completion"])
        return cls(**data)

    def save(self, path: Path) -> None:
        """Save checkpoint to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Write to temp file first, then rename (atomic)
        temp_path = path.with_suffix(".tmp")
        with open(temp_path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        temp_path.rename(path)

    @classmethod
    def load(cls, path: Path) -> "CheckpointState":
        """Load checkpoint from disk."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def mark_extractor_started(self, extractor_id: str) -> None:
        """Mark an extractor as in progress."""
        self.extractors_in_progress = extractor_id
        self.checkpoint_time = datetime.now()

    def mark_extractor_completed(self, extractor_id: str) -> None:
        """Mark an extractor as completed."""
        if extractor_id not in self.extractors_completed:
            self.extractors_completed.append(extractor_id)
        if self.extractors_in_progress == extractor_id:
            self.extractors_in_progress = None
        self.checkpoint_time = datetime.now()

    def mark_page_judged(self, anon_id: str, page_number: int) -> None:
        """Mark a page as judged for an anonymized extractor."""
        if anon_id not in self.judgments_completed:
            self.judgments_completed[anon_id] = []
        if page_number not in self.judgments_completed[anon_id]:
            self.judgments_completed[anon_id].append(page_number)
        self.checkpoint_time = datetime.now()

    def is_extractor_completed(self, extractor_id: str) -> bool:
        """Check if an extractor has completed."""
        return extractor_id in self.extractors_completed

    def is_page_judged(self, anon_id: str, page_number: int) -> bool:
        """Check if a page has been judged."""
        return anon_id in self.judgments_completed and page_number in self.judgments_completed[anon_id]

    def get_pending_pages(self, anon_id: str, total_pages: int) -> list[int]:
        """Get list of pages that still need judging."""
        completed = set(self.judgments_completed.get(anon_id, []))
        return [p for p in range(1, total_pages + 1) if p not in completed]

    def advance_phase(self, new_phase: str) -> None:
        """Advance to the next phase."""
        self.phase = new_phase
        self.checkpoint_time = datetime.now()

    def record_error(self, error: str) -> None:
        """Record an error and increment retry count."""
        self.last_error = error
        self.retry_count += 1
        self.checkpoint_time = datetime.now()

    def clear_error(self) -> None:
        """Clear error state after successful recovery."""
        self.last_error = None
        self.retry_count = 0
