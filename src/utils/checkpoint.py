"""Checkpoint management for resumable runs."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import structlog

from ..models.checkpoint import CheckpointState
from ..errors import CheckpointError

logger = structlog.get_logger()


class CheckpointManager:
    """Manage checkpoints for resumable benchmark runs."""

    def __init__(self, results_dir: Path, run_id: str):
        """
        Initialize checkpoint manager.

        Args:
            results_dir: Base results directory
            run_id: Unique run identifier
        """
        self.results_dir = Path(results_dir)
        self.run_id = run_id
        self.checkpoint_path = self.results_dir / run_id / "checkpoint.json"
        self._state: Optional[CheckpointState] = None
        self._interval = 10  # Default checkpoint interval

    def set_interval(self, interval: int) -> None:
        """Set checkpoint save interval (in pages)."""
        self._interval = interval

    def initialize(self, phase: str = "extraction") -> CheckpointState:
        """Initialize a new checkpoint state."""
        self._state = CheckpointState(
            run_id=self.run_id,
            phase=phase,
            started_at=datetime.now(),
        )
        self._save()
        logger.info("Checkpoint initialized", run_id=self.run_id, phase=phase)
        return self._state

    def load(self) -> Optional[CheckpointState]:
        """Load existing checkpoint if available."""
        if self.checkpoint_path.exists():
            try:
                self._state = CheckpointState.load(self.checkpoint_path)
                logger.info(
                    "Checkpoint loaded",
                    run_id=self.run_id,
                    phase=self._state.phase,
                    extractors_completed=len(self._state.extractors_completed),
                )
                return self._state
            except Exception as e:
                logger.error("Failed to load checkpoint", error=str(e))
                raise CheckpointError(f"Failed to load checkpoint: {e}")
        return None

    def load_or_initialize(self, phase: str = "extraction") -> CheckpointState:
        """Load existing checkpoint or create new one."""
        state = self.load()
        if state:
            return state
        return self.initialize(phase)

    def _save(self) -> None:
        """Save current state to disk."""
        if self._state:
            self._state.save(self.checkpoint_path)

    @property
    def state(self) -> CheckpointState:
        """Get current checkpoint state."""
        if not self._state:
            raise CheckpointError("Checkpoint not initialized")
        return self._state

    def mark_extractor_started(self, extractor_id: str) -> None:
        """Mark an extractor as in progress."""
        self.state.mark_extractor_started(extractor_id)
        self._save()
        logger.debug("Extractor started", extractor_id=extractor_id)

    def mark_extractor_completed(self, extractor_id: str) -> None:
        """Mark an extractor as completed."""
        self.state.mark_extractor_completed(extractor_id)
        self._save()
        logger.info("Extractor completed", extractor_id=extractor_id)

    def mark_page_judged(self, anon_id: str, page_number: int) -> None:
        """Mark a page as judged."""
        self.state.mark_page_judged(anon_id, page_number)

        # Save periodically
        total_judged = sum(len(pages) for pages in self.state.judgments_completed.values())
        if total_judged % self._interval == 0:
            self._save()
            logger.debug("Checkpoint saved", total_pages_judged=total_judged)

    def update_page_progress(self, page_number: int) -> None:
        """Update current page progress."""
        self.state.current_page = page_number

        # Save periodically
        if page_number % self._interval == 0:
            self._save()
            logger.debug("Checkpoint saved", current_page=page_number)

    def advance_phase(self, new_phase: str) -> None:
        """Advance to next phase."""
        self.state.advance_phase(new_phase)
        self._save()
        logger.info("Phase advanced", new_phase=new_phase)

    def record_error(self, error: str) -> None:
        """Record an error."""
        self.state.record_error(error)
        self._save()
        logger.warning("Error recorded in checkpoint", error=error)

    def clear_error(self) -> None:
        """Clear error state after recovery."""
        self.state.clear_error()
        self._save()

    def force_save(self) -> None:
        """Force save checkpoint."""
        self._save()
        logger.debug("Checkpoint force saved")

    def is_extractor_completed(self, extractor_id: str) -> bool:
        """Check if an extractor is completed."""
        return self.state.is_extractor_completed(extractor_id)

    def is_page_judged(self, anon_id: str, page_number: int) -> bool:
        """Check if a page has been judged."""
        return self.state.is_page_judged(anon_id, page_number)

    def get_pending_extractors(self, all_extractors: list[str]) -> list[str]:
        """Get list of extractors that haven't completed."""
        return [e for e in all_extractors if not self.is_extractor_completed(e)]

    def get_pending_pages(self, anon_id: str, total_pages: int) -> list[int]:
        """Get list of pages that need judging."""
        return self.state.get_pending_pages(anon_id, total_pages)

    def delete(self) -> None:
        """Delete checkpoint file."""
        if self.checkpoint_path.exists():
            self.checkpoint_path.unlink()
            logger.info("Checkpoint deleted", run_id=self.run_id)
        self._state = None
