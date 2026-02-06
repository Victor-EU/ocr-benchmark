"""YAML configuration loading with Pydantic validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from pydantic import BaseModel, Field, field_validator


class PageRange(BaseModel):
    """Page range for processing."""
    start: int = 1
    end: Optional[int] = None


class ExtractorConfig(BaseModel):
    """Configuration for a single extractor."""
    enabled: bool = True
    input_mode: str = "full_pdf"
    config: dict[str, Any] = Field(default_factory=dict)


class JudgeConfig(BaseModel):
    """Configuration for a judge."""
    enabled: bool = True
    model: str
    excluded_extractors: list[str] = Field(default_factory=list)
    reduced_weight_extractors: list[str] = Field(default_factory=list)
    # GPT-specific: reasoning effort for thinking models
    reasoning_effort: Optional[str] = None  # "none", "low", "medium", "high", "xhigh"
    # Gemini-specific: thinking level for Gemini 3 models
    thinking_level: Optional[str] = None  # "none", "low", "medium", "high"


class DimensionConfig(BaseModel):
    """Configuration for an evaluation dimension."""
    weight: float
    scale: tuple[int, int]
    na_value: Optional[float] = None

    @field_validator("weight")
    @classmethod
    def validate_weight(cls, v: float) -> float:
        if not 0 <= v <= 1:
            raise ValueError("Weight must be between 0 and 1")
        return v


class EvaluationConfig(BaseModel):
    """Evaluation configuration."""
    dimensions: dict[str, DimensionConfig]

    @field_validator("dimensions")
    @classmethod
    def validate_weights_sum(cls, v: dict[str, DimensionConfig]) -> dict[str, DimensionConfig]:
        total = sum(d.weight for d in v.values())
        if abs(total - 1.0) > 0.001:
            raise ValueError(f"Dimension weights must sum to 1.0, got {total}")
        return v


class RateLimits(BaseModel):
    """API rate limits."""
    openai: int = 500
    google: int = 60
    llama_cloud: int = 30
    landing_ai: int = 60


class ExecutionConfig(BaseModel):
    """Execution configuration."""
    local_extractors_parallel: int = 4
    api_extractors_parallel: int = 2
    judge_parallel: int = 2
    rate_limits: RateLimits = Field(default_factory=RateLimits)
    checkpoint_interval: int = 10
    resume_on_failure: bool = True
    extraction_timeout_seconds: int = 300
    judging_timeout_seconds: int = 120


class OutputConfig(BaseModel):
    """Output configuration."""
    results_dir: str = "results"
    save_raw_responses: bool = True
    generate_sample_comparisons: bool = True
    sample_comparison_pages: list[int] = Field(default_factory=lambda: [1, 10, 50])


class DocumentConfig(BaseModel):
    """Document configuration."""
    source_pdf: str
    page_dpi: int = 300
    page_range: PageRange = Field(default_factory=PageRange)


class BenchmarkMetadata(BaseModel):
    """Benchmark metadata."""
    name: str = "OCR Financial Document Benchmark"
    version: str = "1.0.0"


class BenchmarkConfig(BaseModel):
    """Complete benchmark configuration."""
    benchmark: BenchmarkMetadata = Field(default_factory=BenchmarkMetadata)
    document: DocumentConfig
    extractors: dict[str, ExtractorConfig]
    judges: dict[str, JudgeConfig]
    evaluation: EvaluationConfig
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    def get_enabled_extractors(self) -> dict[str, ExtractorConfig]:
        """Return only enabled extractors."""
        return {k: v for k, v in self.extractors.items() if v.enabled}

    def get_enabled_judges(self) -> dict[str, JudgeConfig]:
        """Return only enabled judges."""
        return {k: v for k, v in self.judges.items() if v.enabled}

    def get_extractor_id(self, name: str) -> str:
        """Extract the extractor ID from config key (e.g., 'E01_pymupdf' -> 'E01')."""
        return name.split("_")[0]


def load_config(config_path: Path | str) -> BenchmarkConfig:
    """Load and validate configuration from YAML file."""
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path) as f:
        raw_config = yaml.safe_load(f)

    return BenchmarkConfig(**raw_config)


def save_config(config: BenchmarkConfig, path: Path | str) -> None:
    """Save configuration to YAML file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        yaml.dump(config.model_dump(), f, default_flow_style=False, sort_keys=False)
