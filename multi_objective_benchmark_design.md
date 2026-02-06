# Multi-Objective OCR Benchmark Design

> A fundamental redesign of the benchmark system to evaluate OCR extractors across distinct, meaningful objectives.

---

## Executive Summary

The current benchmark system conflates three fundamentally different objectives into a single score. This document proposes a redesigned system with **three separate benchmarks**, each answering a specific question:

| Benchmark | Question | Method | Cost |
|-----------|----------|--------|------|
| **1. Raw Information** | "How much text content was extracted?" | Rule-based | Free |
| **2. Table Extraction** | "How well were tables extracted?" | Rule-based | Free |
| **3. Layout Quality** | "How usable is the structured output?" | LLM Judge | ~$8/doc |

---

## Problem Statement: Why The Current System Is Flawed

### Current Formula
```
final_score = 0.30 × text_metrics + 0.10 × table_metrics + 0.60 × llm_score
```

### Issues

#### 1. Text Metrics Measure Format, Not Content

The current text metrics compare normalized strings character-by-character. This penalizes extractors for formatting differences even when content is identical:

```
Reference (Landing AI):  "# Annual Report 2024\n\n**Lufthansa Group**"
Candidate (PyMuPDF):     "Annual Report 2024\nLufthansa Group"
```

**Result:** PyMuPDF scores 40.33 on text metrics despite extracting the SAME information.

#### 2. Table Metrics Are Underweighted

Tables are critical for financial documents, yet they only receive 10% weight. An extractor that perfectly captures all text but misses every table would still score ~75+.

#### 3. LLM Judge Evaluates Too Many Dimensions

The current LLM evaluates text completeness, accuracy, tables, layout, and semantics all at once. These should be separated:
- A system might have perfect text extraction but poor layout
- A system might have excellent tables but miss some text
- Currently, all these get averaged into one opaque score

#### 4. Single Score Hides Trade-offs

A score of "70" tells you nothing about:
- Whether the extractor is good for text search
- Whether it's good for table data extraction
- Whether the output is usable for documents

---

## Proposed Solution: Three Separate Benchmarks

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     MULTI-OBJECTIVE BENCHMARK SYSTEM                         │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌───────────────────────────────────────────────────────────────────────┐ │
│  │ BENCHMARK 1: RAW INFORMATION EXTRACTION                    [RULE-BASED]│ │
│  │                                                                       │ │
│  │ Question: "How much TEXT CONTENT was extracted?"                      │ │
│  │                                                                       │ │
│  │ • Strip ALL formatting from both reference and candidate              │ │
│  │ • Normalize to pure text tokens                                       │ │
│  │ • Compare content only (not format)                                   │ │
│  │                                                                       │ │
│  │ Output: Content recall, precision, F1 score (0-100)                   │ │
│  └───────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
│  ┌───────────────────────────────────────────────────────────────────────┐ │
│  │ BENCHMARK 2: TABLE EXTRACTION                              [RULE-BASED]│ │
│  │                                                                       │ │
│  │ Question: "How well were TABLES extracted?"                           │ │
│  │                                                                       │ │
│  │ • Match reference tables to candidate tables                          │ │
│  │ • Evaluate detection rate and false positives                         │ │
│  │ • Compare structure (rows, columns, headers)                          │ │
│  │ • Compare content (cell-by-cell accuracy)                             │ │
│  │                                                                       │ │
│  │ Output: Detection, structure, content scores (0-100)                  │ │
│  └───────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
│  ┌───────────────────────────────────────────────────────────────────────┐ │
│  │ BENCHMARK 3: LAYOUT & STRUCTURE QUALITY                    [LLM JUDGE] │ │
│  │                                                                       │ │
│  │ Question: "How USABLE is the output? Is structure preserved?"         │ │
│  │                                                                       │ │
│  │ • Evaluate reading order correctness                                  │ │
│  │ • Evaluate heading hierarchy                                          │ │
│  │ • Evaluate list/paragraph formatting                                  │ │
│  │ • Evaluate overall document usability                                 │ │
│  │                                                                       │ │
│  │ Output: Layout quality score (0-100)                                  │ │
│  └───────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Benchmark 1: Raw Information Extraction

### Objective

Measure what percentage of the textual information was captured, **ignoring all formatting**.

### Key Principle

```
"# Heading" and "Heading" contain the SAME information.
"**bold text**" and "bold text" contain the SAME information.
"- item\n- item" and "item item" contain the SAME information.
```

### Normalization Pipeline

```python
import re
from difflib import SequenceMatcher

def normalize_to_pure_content(text: str) -> str:
    """
    Strip ALL formatting, keep only semantic content.

    Examples:
        "# Annual Report 2024" → "annual report 2024"
        "**Revenue**: €35.4bn" → "revenue €35.4bn"
        "- Item 1\n- Item 2"   → "item 1 item 2"
    """
    if not text:
        return ""

    # 1. Remove markdown headers
    text = re.sub(r'^#{1,6}\s*', '', text, flags=re.MULTILINE)

    # 2. Remove bold/italic markers
    text = re.sub(r'\*\*|__', '', text)  # Bold
    text = re.sub(r'\*|_', '', text)      # Italic

    # 3. Remove code markers
    text = re.sub(r'`{1,3}', '', text)

    # 4. Remove link syntax, keep text
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)

    # 5. Remove list markers
    text = re.sub(r'^[-*+]\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\d+\.\s+', '', text, flags=re.MULTILINE)

    # 6. Remove blockquote markers
    text = re.sub(r'^>\s*', '', text, flags=re.MULTILINE)

    # 7. Remove table pipes
    text = re.sub(r'\|', ' ', text)

    # 8. Remove horizontal rules
    text = re.sub(r'^[-*_]{3,}\s*$', '', text, flags=re.MULTILINE)

    # 9. Normalize whitespace
    text = re.sub(r'\s+', ' ', text)

    # 10. Lowercase
    text = text.lower()

    return text.strip()
```

### Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| **Word Recall** | `\|ref ∩ cand\| / \|ref\|` | % of reference words found in candidate |
| **Word Precision** | `\|ref ∩ cand\| / \|cand\|` | % of candidate words that are valid |
| **Word F1** | `2 × R × P / (R + P)` | Harmonic mean (main score) |
| **Sequence Similarity** | `SequenceMatcher.ratio()` | Captures word order preservation |
| **Character Recall** | Character-level recall | Catches partial word matches |

### Combined Score Formula

```python
def compute_raw_content_score(reference: str, candidate: str) -> dict:
    """
    Compute raw information extraction score.

    Returns dict with individual metrics and combined score (0-100).
    """
    ref_norm = normalize_to_pure_content(reference)
    cand_norm = normalize_to_pure_content(candidate)

    # Handle edge cases
    if not ref_norm and not cand_norm:
        return {'combined_score': 100.0, 'note': 'Both empty'}
    if not ref_norm:
        return {'combined_score': 0.0, 'note': 'Reference empty'}
    if not cand_norm:
        return {'combined_score': 0.0, 'note': 'Candidate empty'}

    # Tokenize
    ref_words = ref_norm.split()
    cand_words = cand_norm.split()

    ref_set = set(ref_words)
    cand_set = set(cand_words)

    # Word-level metrics
    intersection = ref_set & cand_set

    recall = len(intersection) / len(ref_set) if ref_set else 1.0
    precision = len(intersection) / len(cand_set) if cand_set else 1.0
    f1 = 2 * recall * precision / (recall + precision) if (recall + precision) > 0 else 0

    # Sequence similarity (captures word order)
    seq_sim = SequenceMatcher(None, ref_norm, cand_norm).ratio()

    # Character-level recall (catches partial matches)
    ref_chars = set(ref_norm.replace(' ', ''))
    cand_chars = set(cand_norm.replace(' ', ''))
    char_recall = len(ref_chars & cand_chars) / len(ref_chars) if ref_chars else 1.0

    # Combined score: weighted average
    # F1 is primary (content match), sequence similarity secondary (order)
    combined_score = (
        0.50 * f1 +           # Content match (primary)
        0.30 * seq_sim +      # Word order preservation
        0.20 * char_recall    # Character coverage
    ) * 100

    return {
        'word_recall': recall,
        'word_precision': precision,
        'word_f1': f1,
        'sequence_similarity': seq_sim,
        'character_recall': char_recall,
        'combined_score': combined_score,
    }
```

### Expected Results

| Extractor | Old Text Score | New Raw Content Score | Why |
|-----------|----------------|----------------------|-----|
| Landing AI | 100.0 | 100.0 | Reference |
| PyMuPDF | 40.3 | **~92** | Extracts text correctly, just without markdown |
| Docling | ~55 | **~85** | Good extraction, some OCR errors |

**PyMuPDF should score HIGH** - it extracts embedded PDF text accurately. The old system penalized it unfairly for not producing markdown.

---

## Benchmark 2: Table Extraction

### Objective

Measure how accurately tables were detected and their content extracted.

### Metrics Hierarchy

```
TABLE EXTRACTION METRICS
│
├── DETECTION METRICS
│   ├── Table Detection Rate: % of reference tables found
│   ├── False Positive Rate: % of candidate tables that don't exist in reference
│   └── Table Count Accuracy: Absolute difference in table counts
│
├── STRUCTURE METRICS
│   ├── Row Count Accuracy: Per-table row count match
│   ├── Column Count Accuracy: Per-table column count match
│   └── Header Detection: Were headers correctly identified?
│
└── CONTENT METRICS
    ├── Cell Accuracy: % of cells with exact content match
    ├── Numeric Precision: Are numbers exactly correct?
    └── Data Completeness: % of reference cell data present
```

### Table Matching Algorithm

```python
from scipy.optimize import linear_sum_assignment
import numpy as np

def compute_table_similarity(ref_table: dict, cand_table: dict) -> float:
    """
    Compute similarity between two tables for matching purposes.
    Returns similarity score 0-1.
    """
    # Structure similarity
    ref_rows = ref_table.get('num_rows', len(ref_table.get('rows', [])))
    ref_cols = ref_table.get('num_cols', len(ref_table.get('headers', [])))
    cand_rows = cand_table.get('num_rows', len(cand_table.get('rows', [])))
    cand_cols = cand_table.get('num_cols', len(cand_table.get('headers', [])))

    row_sim = 1 - abs(ref_rows - cand_rows) / max(ref_rows, cand_rows, 1)
    col_sim = 1 - abs(ref_cols - cand_cols) / max(ref_cols, cand_cols, 1)

    # Content similarity (sample first few cells)
    ref_content = _extract_table_text(ref_table)
    cand_content = _extract_table_text(cand_table)
    content_sim = SequenceMatcher(None, ref_content, cand_content).ratio()

    # Weighted combination
    return 0.3 * row_sim + 0.3 * col_sim + 0.4 * content_sim


def match_tables(ref_tables: list, cand_tables: list) -> list[tuple[int, int]]:
    """
    Match reference tables to candidate tables using Hungarian algorithm.
    Returns list of (ref_idx, cand_idx) pairs.
    """
    if not ref_tables or not cand_tables:
        return []

    # Build cost matrix (negative similarity for minimization)
    n_ref = len(ref_tables)
    n_cand = len(cand_tables)
    cost_matrix = np.zeros((n_ref, n_cand))

    for i, ref_t in enumerate(ref_tables):
        for j, cand_t in enumerate(cand_tables):
            similarity = compute_table_similarity(ref_t, cand_t)
            cost_matrix[i, j] = -similarity  # Negative for minimization

    # Hungarian algorithm for optimal matching
    ref_indices, cand_indices = linear_sum_assignment(cost_matrix)

    # Filter matches below threshold
    matches = []
    for ref_idx, cand_idx in zip(ref_indices, cand_indices):
        similarity = -cost_matrix[ref_idx, cand_idx]
        if similarity >= 0.3:  # Minimum similarity threshold
            matches.append((ref_idx, cand_idx))

    return matches
```

### Cell-by-Cell Accuracy

```python
def compute_cell_accuracy(ref_table: dict, cand_table: dict) -> float:
    """
    Compute cell-by-cell accuracy between matched tables.
    """
    ref_rows = ref_table.get('rows', [])
    cand_rows = cand_table.get('rows', [])

    if not ref_rows:
        return 1.0 if not cand_rows else 0.0

    total_cells = 0
    matching_cells = 0

    for i in range(min(len(ref_rows), len(cand_rows))):
        ref_row = ref_rows[i]
        cand_row = cand_rows[i]

        for j in range(min(len(ref_row), len(cand_row))):
            total_cells += 1

            ref_cell = normalize_cell(ref_row[j])
            cand_cell = normalize_cell(cand_row[j])

            if ref_cell == cand_cell:
                matching_cells += 1
            elif is_numeric_match(ref_cell, cand_cell):
                matching_cells += 0.9  # Partial credit for numeric equivalence

    # Penalize missing rows/columns
    total_cells += abs(len(ref_rows) - len(cand_rows)) * max(len(ref_rows[0]) if ref_rows else 0, 1)

    return matching_cells / total_cells if total_cells > 0 else 0.0


def normalize_cell(value) -> str:
    """Normalize cell value for comparison."""
    if value is None:
        return ""
    s = str(value).strip().lower()
    # Normalize whitespace
    s = re.sub(r'\s+', ' ', s)
    return s


def is_numeric_match(a: str, b: str) -> bool:
    """Check if two values are numerically equivalent."""
    try:
        # Remove currency symbols, commas, etc.
        a_clean = re.sub(r'[€$£,\s]', '', a)
        b_clean = re.sub(r'[€$£,\s]', '', b)
        return float(a_clean) == float(b_clean)
    except ValueError:
        return False
```

### Combined Table Score

```python
def compute_table_benchmark_score(ref_tables: list, cand_tables: list) -> dict:
    """
    Compute comprehensive table extraction score.

    Returns dict with detailed metrics and combined score (0-100).
    """
    # Handle edge cases
    if not ref_tables and not cand_tables:
        return {
            'combined_score': 100.0,
            'na': True,
            'note': 'No tables in document'
        }

    if not ref_tables:
        return {
            'combined_score': 50.0,  # Penalty for hallucinating tables
            'detection_rate': 1.0,
            'false_positive_count': len(cand_tables),
            'note': 'Candidate found tables where none exist in reference'
        }

    if not cand_tables:
        return {
            'combined_score': 0.0,
            'detection_rate': 0.0,
            'note': 'No tables detected by candidate'
        }

    # Match tables
    matches = match_tables(ref_tables, cand_tables)

    # Detection metrics
    detection_rate = len(matches) / len(ref_tables)
    false_positive_count = len(cand_tables) - len(matches)
    false_positive_rate = false_positive_count / len(cand_tables)

    # Structure and content metrics for matched tables
    structure_scores = []
    content_scores = []
    header_scores = []

    for ref_idx, cand_idx in matches:
        ref_t = ref_tables[ref_idx]
        cand_t = cand_tables[cand_idx]

        # Structure accuracy
        ref_rows = ref_t.get('num_rows', len(ref_t.get('rows', [])))
        ref_cols = ref_t.get('num_cols', len(ref_t.get('headers', [])))
        cand_rows = cand_t.get('num_rows', len(cand_t.get('rows', [])))
        cand_cols = cand_t.get('num_cols', len(cand_t.get('headers', [])))

        row_acc = 1 - abs(ref_rows - cand_rows) / max(ref_rows, 1)
        col_acc = 1 - abs(ref_cols - cand_cols) / max(ref_cols, 1)
        structure_scores.append((row_acc + col_acc) / 2)

        # Header accuracy
        ref_headers = ' '.join(str(h) for h in ref_t.get('headers', []))
        cand_headers = ' '.join(str(h) for h in cand_t.get('headers', []))
        header_sim = SequenceMatcher(None, ref_headers.lower(), cand_headers.lower()).ratio()
        header_scores.append(header_sim)

        # Cell content accuracy
        cell_acc = compute_cell_accuracy(ref_t, cand_t)
        content_scores.append(cell_acc)

    # Calculate means (or 0 if no matches)
    mean_structure = sum(structure_scores) / len(structure_scores) if structure_scores else 0
    mean_headers = sum(header_scores) / len(header_scores) if header_scores else 0
    mean_content = sum(content_scores) / len(content_scores) if content_scores else 0

    # Combined score with weights
    combined_score = (
        0.25 * detection_rate +           # Found the tables
        0.10 * (1 - false_positive_rate) + # Didn't hallucinate tables
        0.15 * mean_structure +            # Correct structure
        0.15 * mean_headers +              # Correct headers
        0.35 * mean_content                # Correct cell content
    ) * 100

    return {
        'combined_score': combined_score,
        'detection_rate': detection_rate,
        'false_positive_rate': false_positive_rate,
        'false_positive_count': false_positive_count,
        'structure_accuracy': mean_structure,
        'header_accuracy': mean_headers,
        'content_accuracy': mean_content,
        'tables_found': len(matches),
        'tables_expected': len(ref_tables),
        'tables_in_candidate': len(cand_tables),
    }
```

### Scoring Weights Rationale

| Component | Weight | Rationale |
|-----------|--------|-----------|
| Detection Rate | 25% | Must find the tables first |
| False Positive Penalty | 10% | Don't hallucinate tables |
| Structure Accuracy | 15% | Right rows/columns matters |
| Header Accuracy | 15% | Headers are crucial for understanding |
| Content Accuracy | 35% | Ultimately, data correctness is most important |

---

## Benchmark 3: Layout & Structure Quality (LLM Judge)

### Objective

Measure how usable and well-structured the extraction output is. This is the **only** benchmark requiring LLM evaluation.

### What This Benchmark Does NOT Evaluate

- **Text completeness** → Covered by Benchmark 1
- **Table accuracy** → Covered by Benchmark 2
- **Character-level errors** → Covered by Benchmark 1

### What This Benchmark Evaluates

| Dimension | Weight | Description |
|-----------|--------|-------------|
| **Reading Order** | 25% | Is content in logical sequence? |
| **Heading Hierarchy** | 20% | Are headings properly structured (H1 > H2 > H3)? |
| **List Formatting** | 15% | Are bulleted/numbered lists correctly formatted? |
| **Paragraph Structure** | 15% | Are paragraphs properly separated? |
| **Overall Usability** | 25% | Could someone use this document effectively? |

### LLM Judge Prompt

```markdown
# Layout & Structure Quality Evaluation

You are evaluating the LAYOUT AND STRUCTURE quality of a document extraction.

## IMPORTANT CONTEXT
- Text completeness is evaluated separately (Benchmark 1)
- Table accuracy is evaluated separately (Benchmark 2)
- Focus ONLY on how the content is ORGANIZED and FORMATTED

## Reference Extraction (Landing AI - Gold Standard)

```
{reference_markdown}
```

## Candidate Extraction (to evaluate)

```
{candidate_markdown}
```

## Evaluation Dimensions

Score each dimension from 0-100:

### 1. Reading Order (0-100)
Is the content presented in the correct logical sequence compared to reference?
- 100: Perfect order, flows naturally like the reference
- 80-99: Minor order differences that don't impede understanding
- 60-79: Some sections noticeably out of order
- 40-59: Multiple ordering issues affecting comprehension
- 20-39: Significant jumbling of content
- 0-19: Completely wrong order

### 2. Heading Hierarchy (0-100)
Are headings properly identified and structured?
- 100: Clear H1 > H2 > H3 hierarchy matching reference
- 80-99: Correct hierarchy with minor level inconsistencies
- 60-79: Headings present but hierarchy partially wrong
- 40-59: Many headings at wrong levels or missing
- 20-39: Headings barely recognizable
- 0-19: No heading structure

### 3. List Formatting (0-100)
Are lists properly formatted compared to reference?
- 100: All lists correctly formatted with proper markers
- 80-99: Most lists correct, minor formatting differences
- 60-79: Lists exist but inconsistent formatting
- 40-59: Lists partially recognized
- 20-39: Most lists not properly formatted
- 0-19: Lists not recognized at all

### 4. Paragraph Structure (0-100)
Are paragraphs correctly separated?
- 100: Clean paragraph breaks matching reference
- 80-99: Minor spacing differences
- 60-79: Some run-on paragraphs or extra breaks
- 40-59: Paragraph structure partially lost
- 20-39: Text mostly in wrong chunks
- 0-19: No paragraph structure (one blob or random breaks)

### 5. Overall Usability (0-100)
Could someone use this extraction effectively?
- 100: Publication-ready, matches reference quality
- 80-99: Highly usable with minimal cleanup needed
- 60-79: Usable but requires some reformatting
- 40-59: Usable with significant effort
- 20-39: Difficult to use, major reformatting needed
- 0-19: Barely usable

## Output Format

Respond with this exact JSON structure:

```json
{
  "reading_order": {
    "score": <0-100>,
    "issues": "<specific issues found, or 'None' if perfect>"
  },
  "heading_hierarchy": {
    "score": <0-100>,
    "issues": "<specific issues found>"
  },
  "list_formatting": {
    "score": <0-100>,
    "issues": "<specific issues found>"
  },
  "paragraph_structure": {
    "score": <0-100>,
    "issues": "<specific issues found>"
  },
  "overall_usability": {
    "score": <0-100>,
    "issues": "<specific issues found>"
  },
  "combined_score": <weighted average 0-100>,
  "summary": "<2-3 sentence overall assessment>"
}
```
```

### LLM Judge Implementation

```python
import json
from openai import OpenAI

class LayoutQualityJudge:
    """LLM-based judge for layout and structure quality."""

    MODEL = "gpt-5.2"
    REASONING_EFFORT = "high"

    WEIGHTS = {
        'reading_order': 0.25,
        'heading_hierarchy': 0.20,
        'list_formatting': 0.15,
        'paragraph_structure': 0.15,
        'overall_usability': 0.25,
    }

    def __init__(self, api_key: str = None):
        self.client = OpenAI(api_key=api_key)
        self.prompt_template = self._load_prompt_template()

    def evaluate_page(
        self,
        reference_markdown: str,
        candidate_markdown: str,
    ) -> dict:
        """
        Evaluate layout quality of a single page.

        Returns dict with dimension scores and combined score.
        """
        prompt = self.prompt_template.format(
            reference_markdown=reference_markdown,
            candidate_markdown=candidate_markdown,
        )

        response = self.client.chat.completions.create(
            model=self.MODEL,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            reasoning_effort=self.REASONING_EFFORT,
        )

        result = json.loads(response.choices[0].message.content)

        # Verify combined score calculation
        calculated_combined = sum(
            result[dim]['score'] * weight
            for dim, weight in self.WEIGHTS.items()
        )
        result['combined_score_verified'] = calculated_combined

        return result

    def evaluate_document(
        self,
        reference_pages: list[str],
        candidate_pages: list[str],
    ) -> dict:
        """
        Evaluate layout quality for entire document.

        Returns aggregated scores across all pages.
        """
        page_scores = []

        for i, (ref_page, cand_page) in enumerate(zip(reference_pages, candidate_pages)):
            score = self.evaluate_page(ref_page, cand_page)
            score['page_number'] = i + 1
            page_scores.append(score)

        # Aggregate
        combined_scores = [p['combined_score'] for p in page_scores]

        return {
            'combined_score': sum(combined_scores) / len(combined_scores),
            'page_scores': page_scores,
            'min_score': min(combined_scores),
            'max_score': max(combined_scores),
            'std_dev': statistics.stdev(combined_scores) if len(combined_scores) > 1 else 0,
        }
```

---

## Complete Benchmark Runner

```python
"""
Multi-Objective OCR Benchmark Runner

Usage:
    python run_benchmark.py --reference E06 --candidates E01,E03
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

@dataclass
class BenchmarkResults:
    """Results for a single extractor across all benchmarks."""
    extractor_id: str
    extractor_name: str

    # Benchmark 1: Raw Information
    raw_content_score: float
    raw_content_details: dict

    # Benchmark 2: Tables
    table_score: float
    table_details: dict

    # Benchmark 3: Layout (optional, expensive)
    layout_score: Optional[float] = None
    layout_details: Optional[dict] = None


class MultiObjectiveBenchmark:
    """
    Run three separate benchmarks for OCR evaluation.
    """

    def __init__(
        self,
        reference_extraction: 'FullExtractionResult',
        run_layout_benchmark: bool = True,
    ):
        self.reference = reference_extraction
        self.run_layout = run_layout_benchmark

        if run_layout_benchmark:
            self.layout_judge = LayoutQualityJudge()

    def evaluate_extractor(
        self,
        candidate: 'FullExtractionResult',
    ) -> BenchmarkResults:
        """
        Evaluate a candidate extractor against the reference.
        """
        # Build page-level data
        ref_pages = {p.page_number: p for p in self.reference.pages}

        raw_scores = []
        table_scores = []
        layout_scores = []

        for cand_page in candidate.pages:
            ref_page = ref_pages.get(cand_page.page_number)
            if not ref_page:
                continue

            # Benchmark 1: Raw Content
            ref_text = ref_page.markdown or ref_page.text or ""
            cand_text = cand_page.markdown or cand_page.text or ""
            raw_result = compute_raw_content_score(ref_text, cand_text)
            raw_scores.append(raw_result)

            # Benchmark 2: Tables
            ref_tables = [t.__dict__ for t in ref_page.tables] if ref_page.tables else []
            cand_tables = [t.__dict__ for t in cand_page.tables] if cand_page.tables else []
            table_result = compute_table_benchmark_score(ref_tables, cand_tables)
            table_scores.append(table_result)

            # Benchmark 3: Layout (if enabled)
            if self.run_layout:
                layout_result = self.layout_judge.evaluate_page(ref_text, cand_text)
                layout_scores.append(layout_result)

        # Aggregate scores
        mean_raw = sum(r['combined_score'] for r in raw_scores) / len(raw_scores)
        mean_table = sum(t['combined_score'] for t in table_scores) / len(table_scores)
        mean_layout = sum(l['combined_score'] for l in layout_scores) / len(layout_scores) if layout_scores else None

        return BenchmarkResults(
            extractor_id=candidate.extractor_id,
            extractor_name=candidate.extractor_name,
            raw_content_score=mean_raw,
            raw_content_details={'page_scores': raw_scores},
            table_score=mean_table,
            table_details={'page_scores': table_scores},
            layout_score=mean_layout,
            layout_details={'page_scores': layout_scores} if layout_scores else None,
        )

    def generate_report(self, results: list[BenchmarkResults]) -> str:
        """Generate markdown report of benchmark results."""

        lines = [
            "# Multi-Objective OCR Benchmark Results\n",
            "## Summary\n",
            "| Extractor | Raw Content | Tables | Layout |",
            "|-----------|-------------|--------|--------|",
        ]

        for r in sorted(results, key=lambda x: -x.raw_content_score):
            layout_str = f"{r.layout_score:.1f}" if r.layout_score else "N/A"
            lines.append(
                f"| {r.extractor_name} | {r.raw_content_score:.1f} | "
                f"{r.table_score:.1f} | {layout_str} |"
            )

        lines.extend([
            "\n## Interpretation\n",
            "- **Raw Content**: How much text was extracted (ignoring formatting)",
            "- **Tables**: How accurately tables were extracted",
            "- **Layout**: How well structure/formatting was preserved\n",
            "### Use Case Recommendations\n",
        ])

        # Find winners
        best_raw = max(results, key=lambda x: x.raw_content_score)
        best_table = max(results, key=lambda x: x.table_score)
        best_layout = max(results, key=lambda x: x.layout_score or 0)

        lines.extend([
            f"- **Text search/RAG**: Use **{best_raw.extractor_name}** (best raw content)",
            f"- **Data extraction**: Use **{best_table.extractor_name}** (best tables)",
            f"- **Document generation**: Use **{best_layout.extractor_name}** (best layout)",
        ])

        return "\n".join(lines)
```

---

## Expected Results

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    MULTI-OBJECTIVE BENCHMARK RESULTS                         │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Extractor     │ Raw Content │ Tables  │ Layout  │                         │
│  ──────────────┼─────────────┼─────────┼─────────┤                         │
│  Landing AI    │   100.0     │  100.0  │  100.0  │  (Reference)            │
│  PyMuPDF       │    92.0     │   35.0  │   45.0  │  Best for text search   │
│  Docling       │    85.0     │   78.0  │   72.0  │  Balanced               │
│  GPT-5.2       │    88.0     │   85.0  │   92.0  │  Best for documents     │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  KEY INSIGHT:                                                               │
│                                                                             │
│  The old single-score system said: "PyMuPDF = 70, Docling = 75"            │
│  Conclusion: "Docling is better"                                            │
│                                                                             │
│  The new system reveals:                                                    │
│  - PyMuPDF extracts MORE text content (92 vs 85)                           │
│  - Docling extracts BETTER tables (78 vs 35)                               │
│  - Docling preserves BETTER layout (72 vs 45)                              │
│                                                                             │
│  Conclusion: "It depends on your use case!"                                │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Benefits Summary

| Aspect | Old System | New System |
|--------|------------|------------|
| **Objectives** | Mixed into one score | Separated by purpose |
| **Text evaluation** | Penalizes format differences | Compares content only |
| **Table evaluation** | 10% weight, buried | Dedicated benchmark |
| **Layout evaluation** | Mixed with accuracy | Dedicated LLM benchmark |
| **Cost** | 100% uses LLM | 33% uses LLM |
| **Reproducibility** | LLM variance everywhere | 2/3 deterministic |
| **Diagnostics** | Single opaque score | Multi-dimensional insight |
| **Fairness** | Penalizes raw extractors | Fair comparison |

---

## Implementation Roadmap

### Phase 1: Core Implementation
1. [ ] Implement `normalize_to_pure_content()` function
2. [ ] Implement `compute_raw_content_score()` function
3. [ ] Implement table matching with Hungarian algorithm
4. [ ] Implement `compute_table_benchmark_score()` function
5. [ ] Create new LLM prompt for layout-only evaluation
6. [ ] Implement `LayoutQualityJudge` class

### Phase 2: Integration
7. [ ] Create `MultiObjectiveBenchmark` runner class
8. [ ] Add CLI interface for running benchmarks
9. [ ] Create report generation (markdown + CSV)
10. [ ] Add visualization dashboard

### Phase 3: Validation
11. [ ] Run on existing extractions (Landing AI, PyMuPDF, Docling)
12. [ ] Verify PyMuPDF scores high on raw content
13. [ ] Verify Docling scores appropriately on tables
14. [ ] Compare insights to old single-score system

---

## Appendix: Normalization Edge Cases

### Handled Cases

| Input | Normalized Output |
|-------|-------------------|
| `# Heading` | `heading` |
| `**bold**` | `bold` |
| `*italic*` | `italic` |
| `[link](url)` | `link` |
| `- item` | `item` |
| `1. item` | `item` |
| `> quote` | `quote` |
| `\|table\|cell\|` | `table cell` |
| `Multiple   spaces` | `multiple spaces` |

### Open Questions

1. **Currency symbols**: Should `€35.4bn` and `35.4 billion euros` be considered equivalent?
   - Current: Treated as different
   - Alternative: Normalize currency expressions

2. **Abbreviations**: Should `Lufthansa AG` and `Lufthansa` match?
   - Current: Partial match (word overlap)
   - Alternative: Expansion dictionary

3. **Numbers**: Should `1,234.56` and `1234.56` match?
   - Current: Different strings
   - Recommendation: Normalize number formatting

---

## References

- Original benchmark: `src/comparison/reference_scorer.py`
- Current metrics: `src/comparison/metrics.py`
- Current LLM judge: `src/comparison/reference_judge.py`
