"""E04: PaddleOCR-VL extractor (Vision-Language model)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import structlog

from ..models.extraction import FullExtractionResult, PageExtraction
from ..utils.pdf_utils import pdf_to_images
from .base import BaseExtractor
from .registry import ExtractorRegistry

logger = structlog.get_logger()


@ExtractorRegistry.register
class PaddleExtractor(BaseExtractor):
    """Extract text using PaddleOCR Vision-Language model."""

    EXTRACTOR_ID = "E04"
    EXTRACTOR_NAME = "PaddleOCR-VL"
    INPUT_MODE = "page_images"
    PROVIDER = None  # Local extractor

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)

        self.device = self.config.get("device", "cuda")
        self.model_name = self.config.get("model", "PP-OCRv4")
        self._model = None

    @property
    def requires_gpu(self) -> bool:
        return self.device == "cuda"

    def _load_model(self):
        """Lazy load the PaddleOCR model."""
        if self._model is None:
            try:
                from paddleocr import PaddleOCR

                self._model = PaddleOCR(
                    use_angle_cls=True,
                    lang="en",
                    use_gpu=(self.device == "cuda"),
                    show_log=False,
                )
                logger.info("PaddleOCR model loaded", device=self.device)
            except ImportError:
                # Fallback to transformers-based approach
                logger.warning("PaddleOCR not available, using transformers fallback")
                self._load_transformers_model()

    def _load_transformers_model(self):
        """Load a Vision-Language model via transformers as fallback."""
        try:
            from transformers import AutoProcessor, AutoModelForVision2Seq
            import torch

            model_id = "microsoft/Florence-2-base"  # Alternative VLM

            self._processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
            self._vlm_model = AutoModelForVision2Seq.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                trust_remote_code=True,
            )

            if self.device == "cuda":
                self._vlm_model = self._vlm_model.cuda()

            self._model = "transformers"
            logger.info("Transformers VLM model loaded", device=self.device)
        except Exception as e:
            logger.error("Failed to load any VLM model", error=str(e))
            raise

    def extract(self, pdf_path: Path, run_id: str) -> FullExtractionResult:
        """Extract text from all pages using PaddleOCR-VL."""
        started_at = datetime.now()
        result = self._create_base_result(run_id, pdf_path, started_at)
        result.raw_output_format = "text"
        result.page_alignment_method = "native"
        result.page_alignment_confidence = 1.0

        logger.info("Starting PaddleOCR-VL extraction", pdf=pdf_path.name)

        try:
            self._load_model()

            # Convert PDF to images
            images = pdf_to_images(pdf_path, dpi=300)

            pages: list[PageExtraction] = []
            full_text_parts: list[str] = []

            for page_num, img in enumerate(images, 1):
                page_start = datetime.now()

                try:
                    if self._model == "transformers":
                        text, confidence = self._extract_with_transformers(img)
                    else:
                        text, confidence = self._extract_with_paddle(img)

                    full_text_parts.append(text)

                    page_extraction = PageExtraction(
                        page_number=page_num,
                        text=text,
                        confidence=confidence,
                        extraction_time_ms=(datetime.now() - page_start).total_seconds() * 1000,
                    )
                    pages.append(page_extraction)

                except Exception as e:
                    logger.warning("Page extraction failed", page=page_num, error=str(e))
                    pages.append(PageExtraction(
                        page_number=page_num,
                        text="",
                        error=str(e),
                        extraction_time_ms=(datetime.now() - page_start).total_seconds() * 1000,
                    ))

            result.pages = pages
            result.full_text = "\n\n".join(full_text_parts)

            # Track GPU memory if available
            if self.device == "cuda":
                try:
                    import torch
                    if torch.cuda.is_available():
                        result.gpu_memory_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
                except Exception:
                    pass

        except Exception as e:
            logger.error("PaddleOCR-VL extraction failed", error=str(e))
            from ..models.extraction import ExtractionErrorInfo
            result.errors.append(ExtractionErrorInfo(
                error_type="parse_error",
                error_message=str(e),
                timestamp=datetime.now(),
            ))

        return self._finalize_result(result)

    def _extract_with_paddle(self, img) -> tuple[str, float]:
        """Extract text using PaddleOCR."""
        import numpy as np

        # Convert PIL Image to numpy array
        img_array = np.array(img)

        # Run OCR
        ocr_result = self._model.ocr(img_array, cls=True)

        # Parse results
        lines = []
        confidences = []

        if ocr_result and ocr_result[0]:
            for line in ocr_result[0]:
                text = line[1][0]
                conf = line[1][1]
                lines.append(text)
                confidences.append(conf)

        text = "\n".join(lines)
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

        return text, avg_confidence

    def _extract_with_transformers(self, img) -> tuple[str, float]:
        """Extract text using transformers VLM."""
        import torch

        # Prepare prompt for OCR
        prompt = "<OCR>"

        inputs = self._processor(
            text=prompt,
            images=img,
            return_tensors="pt",
        )

        if self.device == "cuda":
            inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            generated_ids = self._vlm_model.generate(
                **inputs,
                max_new_tokens=4096,
                num_beams=3,
            )

        generated_text = self._processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )[0]

        # Clean up the response
        text = generated_text.replace(prompt, "").strip()

        return text, 0.8  # Approximate confidence for VLM

    def extract_page(self, pdf_path: Path, page_number: int) -> PageExtraction:
        """Extract a single page."""
        self._load_model()

        images = pdf_to_images(pdf_path, dpi=300, page_range=(page_number, page_number))
        img = images[0]

        if self._model == "transformers":
            text, confidence = self._extract_with_transformers(img)
        else:
            text, confidence = self._extract_with_paddle(img)

        return PageExtraction(
            page_number=page_number,
            text=text,
            confidence=confidence,
        )
