"""Extractor registry for discovery and factory."""

from __future__ import annotations

from typing import Any, Dict, Optional, Type

from .base import BaseExtractor


class ExtractorRegistry:
    """Registry for extractor discovery and instantiation."""

    _extractors: dict[str, Type[BaseExtractor]] = {}

    @classmethod
    def register(cls, extractor_class: Type[BaseExtractor]) -> Type[BaseExtractor]:
        """
        Register an extractor class.

        Can be used as a decorator:
            @ExtractorRegistry.register
            class MyExtractor(BaseExtractor):
                ...
        """
        extractor_id = extractor_class.EXTRACTOR_ID
        cls._extractors[extractor_id] = extractor_class
        return extractor_class

    @classmethod
    def get(cls, extractor_id: str) -> Optional[Type[BaseExtractor]]:
        """Get extractor class by ID."""
        return cls._extractors.get(extractor_id)

    @classmethod
    def create(
        cls,
        extractor_id: str,
        config: dict[str, Any] | None = None,
    ) -> BaseExtractor:
        """
        Create an extractor instance.

        Args:
            extractor_id: Extractor ID (e.g., "E01")
            config: Extractor-specific configuration

        Returns:
            Instantiated extractor

        Raises:
            ValueError: If extractor ID is not found
        """
        extractor_class = cls.get(extractor_id)
        if not extractor_class:
            available = ", ".join(cls._extractors.keys())
            raise ValueError(f"Unknown extractor: {extractor_id}. Available: {available}")

        return extractor_class(config)

    @classmethod
    def list_all(cls) -> list[str]:
        """List all registered extractor IDs."""
        return list(cls._extractors.keys())

    @classmethod
    def get_all(cls) -> dict[str, Type[BaseExtractor]]:
        """Get all registered extractors."""
        return cls._extractors.copy()

    @classmethod
    def get_by_provider(cls, provider: str) -> list[Type[BaseExtractor]]:
        """Get all extractors for a specific provider."""
        return [
            ext for ext in cls._extractors.values()
            if ext.PROVIDER == provider
        ]

    @classmethod
    def get_api_extractors(cls) -> list[Type[BaseExtractor]]:
        """Get all API-based extractors."""
        return [
            ext for ext in cls._extractors.values()
            if ext.PROVIDER is not None
        ]

    @classmethod
    def get_local_extractors(cls) -> list[Type[BaseExtractor]]:
        """Get all local (non-API) extractors."""
        return [
            ext for ext in cls._extractors.values()
            if ext.PROVIDER is None
        ]


def get_extractor(extractor_id: str, config: dict[str, Any] | None = None) -> BaseExtractor:
    """Convenience function to get an extractor instance."""
    return ExtractorRegistry.create(extractor_id, config)


# Import all extractors to trigger registration
def _register_all_extractors():
    """Import all extractor modules to register them."""
    from . import (
        pymupdf_extractor,
        tesseract_extractor,
        docling_extractor,
        paddle_extractor,
        llamaparse_extractor,
        landing_extractor,
        gpt_extractor,
        gemini_flash_extractor,
        gemini_pro_extractor,
    )


# Call on module import
_register_all_extractors()
