# OCR Benchmark Plan: Financial Document Parsing

## Objective
Benchmark OCR and document parsing tools on financial documents (annual reports) with focus on full layout understanding, using LLM-as-judge methodology with blind evaluation.

---

## Tools Being Benchmarked

| ID | Tool | Type | Category |
|----|------|------|----------|
| `E01` | PyMuPDF | Library | Baseline (native PDF) |
| `E02` | Tesseract OCR | Traditional OCR | Baseline (image-based) |
| `E03` | Docling | Library (IBM) | Document parsing |
| `E04` | PaddleOCR-VL-1.5 | VLM Model | Vision-language OCR |
| `E05` | LlamaIndex/LlamaParse | API | Document parsing |
| `E06` | Landing AI | API | Vision AI platform |
| `E07` | GPT 5.2 | VLM API | Multimodal LLM |
| `E08` | Gemini 3 Flash | VLM API | Fast VLM |
| `E09` | Gemini 3 Pro | VLM API | High-quality VLM |

## Judges

| ID | Model | Notes |
|----|-------|-------|
| `J01` | GPT 5.2 Think | Extended reasoning mode |
| `J02` | Gemini 3 Pro | High-quality evaluation |

---

## Blind Judging Protocol

### The Problem
GPT 5.2 and Gemini 3 Pro are **both extractors AND judges**. This creates bias risk:
- Self-favoritism (consciously or unconsciously)
- Recognition of own output style
- Unfair penalization of competitors

### Solution: Anonymized Evaluation

All extractions are anonymized before judging. Judges only see randomized IDs.

```
┌─────────────────────────────────────────────────────────────────┐
│                    BLIND JUDGING PIPELINE                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  STEP 1: EXTRACTION                                             │
│  ├── Run all 9 extractors on document                           │
│  ├── Store outputs with real tool IDs (E01-E09)                 │
│  └── Location: results/{run_id}/extractions/                    │
│                                                                 │
│  STEP 2: ANONYMIZATION                                          │
│  ├── Generate random UUID for each extraction                   │
│  ├── Create mapping file (encrypted/secured)                    │
│  │   └── mapping.json: {"uuid_abc123": "E07", ...}              │
│  ├── Strip any identifying metadata                             │
│  │   └── Remove model signatures, API headers, timestamps       │
│  └── Location: results/{run_id}/anonymized/                     │
│                                                                 │
│  STEP 3: JUDGING                                                │
│  ├── Judges receive ONLY anonymized outputs                     │
│  ├── Each judge evaluates ALL outputs (including own)           │
│  ├── Judges see: "Extraction A", "Extraction B", etc.           │
│  └── Location: results/{run_id}/judgments/                      │
│                                                                 │
│  STEP 4: REVEAL & AGGREGATION                                   │
│  ├── Load mapping file                                          │
│  ├── De-anonymize scores                                        │
│  ├── Apply cross-judge rules (see below)                        │
│  └── Compute final rankings                                     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Cross-Judge Rules

Even with anonymization, we add extra safeguards:

| Extractor | GPT 5.2 Judge Score | Gemini 3 Pro Judge Score | Final Score |
|-----------|---------------------|--------------------------|-------------|
| GPT 5.2 (E07) | ❌ EXCLUDED | ✅ Used | Gemini only |
| Gemini 3 Pro (E09) | ✅ Used | ❌ EXCLUDED | GPT only |
| Gemini 3 Flash (E08) | ✅ Used | ⚠️ Weight 0.5 | Weighted avg |
| All others | ✅ Used | ✅ Used | Average |

**Rationale:**
- Models cannot judge their own output (even anonymized)
- Gemini 3 Pro judges Gemini 3 Flash with reduced weight (same family)
- All other tools get averaged scores from both judges

### Anonymization Implementation

```python
import uuid
import json
import hashlib
from pathlib import Path

class BlindingManager:
    def __init__(self, run_id: str):
        self.run_id = run_id
        self.mapping = {}
        self.reverse_mapping = {}
    
    def anonymize_extraction(self, tool_id: str, content: str) -> tuple[str, str]:
        """
        Returns (anonymous_id, sanitized_content)
        """
        # Generate deterministic but unguessable ID
        anon_id = str(uuid.uuid4())[:8].upper()
        
        # Store mapping
        self.mapping[anon_id] = tool_id
        self.reverse_mapping[tool_id] = anon_id
        
        # Sanitize content - remove any identifying markers
        sanitized = self._sanitize(content)
        
        return anon_id, sanitized
    
    def _sanitize(self, content: str) -> str:
        """Remove potential identifying information"""
        # Remove common model signatures
        patterns_to_remove = [
            r'Generated by .*',
            r'Model: .*',
            r'API Version: .*',
            r'<!-- .* -->',  # HTML comments often contain metadata
        ]
        # ... apply regex replacements
        return content
    
    def save_mapping(self, path: Path, encrypt: bool = True):
        """Save mapping securely - only revealed after judging"""
        data = json.dumps(self.mapping)
        if encrypt:
            # In production: use proper encryption
            data = self._encrypt(data)
        path.write_text(data)
    
    def reveal(self, anon_id: str) -> str:
        """Reveal true tool ID after judging complete"""
        return self.mapping.get(anon_id, "UNKNOWN")
```

---

## Evaluation Dimensions

| Dimension | Weight | Description |
|-----------|--------|-------------|
| Text Completeness | 25% | Captures all text from document |
| Text Accuracy | 25% | No OCR errors, typos, hallucinations |
| Table Extraction | 20% | Tables correctly structured (rows, cols, cells) |
| Layout Understanding | 20% | Sections, hierarchy, reading order preserved |
| Structure Bonus | 10% | Adds useful structure beyond raw text |

## Judge Prompt Template

```markdown
You are evaluating document extraction quality. You will see multiple 
anonymized extractions of the same document page.

## Reference (Native PDF Text):
{reference_text}

## Original Document Page:
[Image of page provided]

## Extraction to Evaluate:
**ID: {anonymous_id}**

{extraction_content}

---

## Evaluation Criteria

Rate each dimension from 1-10:

1. **Text Completeness (1-10)**
   - 10: All text captured
   - 7-9: Minor omissions
   - 4-6: Significant missing content
   - 1-3: Major portions missing

2. **Text Accuracy (1-10)**
   - 10: Perfect accuracy
   - 7-9: Minor typos/errors
   - 4-6: Noticeable errors affecting readability
   - 1-3: Severe errors or hallucinations

3. **Table Extraction (1-10)**
   - 10: Perfect table structure
   - 7-9: Minor cell/alignment issues
   - 4-6: Structure partially preserved
   - 1-3: Tables broken or unreadable
   - N/A: No tables on page (score as 7)

4. **Layout Understanding (1-10)**
   - 10: Perfect section/hierarchy preservation
   - 7-9: Minor ordering issues
   - 4-6: Some structure lost
   - 1-3: No meaningful structure

5. **Structure Bonus (0-3)**
   - +3: Exceptional structure (semantic markup, relationships)
   - +2: Good structure (clear sections, formatted tables)
   - +1: Basic structure
   - +0: Raw text only

## Response Format (JSON only):

{
  "extraction_id": "{anonymous_id}",
  "scores": {
    "text_completeness": <1-10>,
    "text_accuracy": <1-10>,
    "table_extraction": <1-10>,
    "layout_understanding": <1-10>,
    "structure_bonus": <0-3>
  },
  "total": <calculated>,
  "reasoning": "<brief explanation of scores>"
}
```

---

## Scoring Aggregation

```python
def compute_final_score(tool_id: str, judgments: dict) -> float:
    """
    Compute final score with cross-judge rules applied.
    
    judgments = {
        "J01": {"text_completeness": 8, ...},  # GPT 5.2 Think
        "J02": {"text_completeness": 7, ...},  # Gemini 3 Pro
    }
    """
    weights = {
        "text_completeness": 0.25,
        "text_accuracy": 0.25,
        "table_extraction": 0.20,
        "layout_understanding": 0.20,
        "structure_bonus": 0.10 * (10/3),  # Normalize 0-3 to 0-10 scale
    }
    
    # Determine which judge scores to use
    if tool_id == "E07":  # GPT 5.2 extracted
        valid_judges = ["J02"]  # Only Gemini judges
        judge_weights = {"J02": 1.0}
    elif tool_id == "E09":  # Gemini 3 Pro extracted
        valid_judges = ["J01"]  # Only GPT judges
        judge_weights = {"J01": 1.0}
    elif tool_id == "E08":  # Gemini 3 Flash extracted
        valid_judges = ["J01", "J02"]
        judge_weights = {"J01": 1.0, "J02": 0.5}  # Reduced weight for same family
    else:
        valid_judges = ["J01", "J02"]
        judge_weights = {"J01": 1.0, "J02": 1.0}
    
    # Compute weighted average across judges
    total_score = 0
    total_weight = 0
    
    for judge_id in valid_judges:
        if judge_id not in judgments:
            continue
        j = judgments[judge_id]
        judge_w = judge_weights[judge_id]
        
        score = sum(
            j["scores"][dim] * dim_w 
            for dim, dim_w in weights.items()
        )
        total_score += score * judge_w
        total_weight += judge_w
    
    return total_score / total_weight if total_weight > 0 else 0
```

---

## Project Structure

```
ocr-benchmark/
├── README.md
├── requirements.txt
├── configs/
│   └── benchmark_config.yaml
│
├── datasets/
│   └── lufthansa_annual_report/
│       ├── full.pdf
│       └── pages/                    # Individual page images
│           ├── page_001.png
│           ├── page_002.png
│           └── ...
│
├── src/
│   ├── __init__.py
│   │
│   ├── extractors/
│   │   ├── __init__.py
│   │   ├── base.py                   # Abstract extractor interface
│   │   ├── pymupdf_extractor.py      # E01
│   │   ├── tesseract_extractor.py    # E02
│   │   ├── docling_extractor.py      # E03
│   │   ├── paddle_extractor.py       # E04
│   │   ├── llamaparse_extractor.py   # E05
│   │   ├── landing_extractor.py      # E06
│   │   ├── gpt_extractor.py          # E07
│   │   ├── gemini_flash_extractor.py # E08
│   │   └── gemini_pro_extractor.py   # E09
│   │
│   ├── blinding/
│   │   ├── __init__.py
│   │   ├── anonymizer.py             # Anonymization logic
│   │   └── revealer.py               # De-anonymization after judging
│   │
│   ├── judges/
│   │   ├── __init__.py
│   │   ├── base.py                   # Abstract judge interface
│   │   ├── gpt_judge.py              # J01
│   │   ├── gemini_judge.py           # J02
│   │   └── prompts/
│   │       └── evaluation_prompt.md
│   │
│   ├── aggregation/
│   │   ├── __init__.py
│   │   ├── scorer.py                 # Apply cross-judge rules
│   │   └── rankings.py               # Compute final rankings
│   │
│   └── reporting/
│       ├── __init__.py
│       ├── html_report.py
│       └── templates/
│           └── report.html.jinja2
│
├── scripts/
│   ├── 01_prepare_dataset.py         # Split PDF into pages
│   ├── 02_run_extractions.py         # Run all extractors
│   ├── 03_anonymize.py               # Blind the outputs
│   ├── 04_run_judging.py             # Run LLM judges
│   ├── 05_reveal_and_score.py        # De-anonymize & compute scores
│   └── 06_generate_report.py         # Create HTML report
│
└── results/
    └── {run_id}/
        ├── config.yaml               # Frozen config for this run
        ├── extractions/
        │   ├── E01/
        │   │   ├── page_001.json
        │   │   └── ...
        │   └── ...
        ├── anonymized/
        │   ├── mapping.json.enc      # Encrypted mapping
        │   ├── A1B2C3D4/             # Anonymized extraction
        │   │   ├── page_001.json
        │   │   └── ...
        │   └── ...
        ├── judgments/
        │   ├── J01/                  # GPT 5.2 Think judgments
        │   │   ├── A1B2C3D4_page_001.json
        │   │   └── ...
        │   └── J02/                  # Gemini 3 Pro judgments
        │       └── ...
        ├── scores/
        │   ├── raw_scores.json       # All scores by tool
        │   └── final_rankings.json   # Aggregated results
        └── report/
            ├── report.html
            └── assets/
```

---

## Execution Flow

```bash
# 1. Prepare dataset
python scripts/01_prepare_dataset.py --pdf datasets/lufthansa.pdf

# 2. Run all extractors
python scripts/02_run_extractions.py --config configs/benchmark_config.yaml

# 3. Anonymize outputs
python scripts/03_anonymize.py --run-id 2024-01-15_001

# 4. Run judges (on anonymized data)
python scripts/04_run_judging.py --run-id 2024-01-15_001

# 5. Reveal and score
python scripts/05_reveal_and_score.py --run-id 2024-01-15_001

# 6. Generate report
python scripts/06_generate_report.py --run-id 2024-01-15_001
```

---

## Sample Results Format

### Final Rankings (final_rankings.json)

```json
{
  "run_id": "2024-01-15_001",
  "document": "lufthansa_annual_report_2023",
  "pages_evaluated": 20,
  "rankings": [
    {
      "rank": 1,
      "tool_id": "E07",
      "tool_name": "GPT 5.2",
      "final_score": 8.73,
      "scores_by_dimension": {
        "text_completeness": 9.2,
        "text_accuracy": 8.8,
        "table_extraction": 8.1,
        "layout_understanding": 8.5,
        "structure_bonus": 2.4
      },
      "judged_by": ["J02"],
      "notes": "Self-exclusion applied"
    },
    {
      "rank": 2,
      "tool_id": "E03",
      "tool_name": "Docling",
      "final_score": 8.45,
      "judged_by": ["J01", "J02"],
      "notes": null
    }
    // ... more tools
  ],
  "metadata": {
    "timestamp": "2024-01-15T14:30:00Z",
    "judges_used": ["J01", "J02"],
    "anonymization_verified": true
  }
}
```

---

## Cost Estimation

| Component | Estimate |
|-----------|----------|
| 9 extractors × 20 pages | ~$5-50 (varies by API) |
| 2 judges × 9 extractions × 20 pages | ~$20-40 |
| **Total per run** | **~$25-90** |

---

## Next Steps

1. [ ] Set up project structure
2. [ ] Implement base extractor/judge interfaces
3. [ ] Implement anonymization module
4. [ ] Build extractors one by one
5. [ ] Build judges with prompt tuning
6. [ ] Test on sample pages before full run
7. [ ] Run benchmark
8. [ ] Analyze results and iterate
