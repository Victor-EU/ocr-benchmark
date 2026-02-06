# Document Structure Analysis: Lufthansa Annual Report 2024

**Reference Extractor**: Landing AI (E06)
**Analysis Date**: 2026-02-02
**Document**: Lufthansa Group Annual Report 2024 (403 pages)

---

## Executive Summary

This analysis profiles the document structure using Landing AI's extraction as ground truth. Understanding the document composition is essential for designing meaningful benchmarks.

### Document at a Glance

| Metric | Value |
|--------|-------|
| Total Pages | 403 |
| Total Words | 278,856 |
| Total Tables | 311 |
| Total Table Cells | 20,727 |
| Total Figures | 217 |
| Avg Words/Page | 692 |

---

## Three Independent Benchmarks

We evaluate extractors using **three separate metrics**, each measuring a distinct capability:

```
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│   BENCHMARK 1: TEXT CONTENT                                     │
│   ─────────────────────────                                     │
│   Did we capture the words?                                     │
│   • Word recall & precision                                     │
│   • Character-level coverage                                    │
│   • Sequence similarity (word order)                            │
│                                                                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   BENCHMARK 2: TABLE EXTRACTION                                 │
│   ─────────────────────────────                                 │
│   Did we capture tables correctly?                              │
│   • Table detection rate                                        │
│   • Structure accuracy (rows/columns)                           │
│   • Cell content accuracy                                       │
│                                                                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   BENCHMARK 3: STRUCTURE                                        │
│   ──────────────────────                                        │
│   Did we preserve formatting?                                   │
│   • Heading preservation                                        │
│   • List preservation                                           │
│   • Figure/image markers                                        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

Each benchmark produces a score from 0-100. **No weighting. No combining.** Three independent numbers that reveal what each extractor does well.

---

## Document Composition

### Page Type Distribution

| Page Type | Count | % | Description |
|-----------|-------|---|-------------|
| **Narrative** | 179 | 44.4% | Text only, no tables |
| **Mixed** | 173 | 42.9% | Text + tables together |
| **Table-Heavy** | 36 | 8.9% | Tables dominate (>60% content) |
| **TOC** | 15 | 3.7% | Table of contents, indices |

```
Page Type Distribution:

Narrative     ████████████████████████████████████░░░░░  44.4%
Mixed         ███████████████████████████████████░░░░░░  42.9%
Table-Heavy   ███████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░   8.9%
TOC           ███░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░   3.7%
```

### What This Means for Each Benchmark

| Benchmark | Relevant Pages | % of Document |
|-----------|----------------|---------------|
| Text Content | All 403 pages | 100% |
| Table Extraction | 224 pages with tables | 55.6% |
| Structure | 224 pages with structure elements | 55.6% |

---

## Benchmark 1: Text Content Analysis

### What We Measure

- **Word Recall**: What % of reference words appear in candidate?
- **Word Precision**: What % of candidate words are correct?
- **Sequence Similarity**: Is the word order preserved?

### Document Characteristics for Text Benchmark

| Metric | Value |
|--------|-------|
| Total Words | 278,856 |
| Avg Words/Page | 692 |
| Min Words/Page | 126 (page 379) |
| Max Words/Page | 1,058 (page 335) |

### Word Count Distribution

| Words/Page | Page Count | % |
|------------|------------|---|
| 0-300 | 22 | 5.5% |
| 300-500 | 52 | 12.9% |
| 500-700 | 107 | 26.6% |
| 700-900 | 138 | 34.2% |
| 900+ | 84 | 20.8% |

### Text Extraction Challenges

1. **Hyphenated words** - Words split across lines
2. **Multi-column layouts** - Reading order matters
3. **Headers/footers** - Page numbers, running titles
4. **Special characters** - Currency symbols, percentages

---

## Benchmark 2: Table Extraction Analysis

### What We Measure

- **Detection Rate**: Did we find all tables?
- **Structure Accuracy**: Correct rows and columns?
- **Cell Accuracy**: Correct cell content?

### Table Statistics

| Metric | Value |
|--------|-------|
| Total Tables | 311 |
| Total Cells | 20,727 |
| Avg Rows/Table | 12.8 |
| Avg Columns/Table | 4.8 |
| Avg Cells/Table | 66.6 |
| Max Cells (single table) | 341 |

### Tables Per Page

| Tables on Page | Pages | % |
|----------------|-------|---|
| 0 | 179 | 44.4% |
| 1 | 168 | 41.7% |
| 2 | 42 | 10.4% |
| 3+ | 14 | 3.5% |

### Table Size Distribution

| Size | Cells | Count | % |
|------|-------|-------|---|
| Small | 1-20 | ~80 | 26% |
| Medium | 21-50 | ~95 | 31% |
| Large | 51-100 | ~85 | 27% |
| Very Large | 101-200 | ~40 | 13% |
| Massive | 200+ | ~11 | 3% |

### Table Complexity Factors

| Factor | Prevalence | Challenge |
|--------|------------|-----------|
| Merged cells | ~65% of tables | Cell spanning detection |
| Header rows | ~90% of tables | Header vs data distinction |
| Numeric data | ~70% of tables | Precision required |
| Empty cells | Common | Sparse table handling |

### Critical Table Pages

| Page Range | Tables | Description |
|------------|--------|-------------|
| 240-243 | 8 | Financial statements |
| 130-138 | 9 | Remuneration tables |
| 108-111 | 4 | Large data tables (180+ cells each) |
| 370-378 | 6 | Index tables (largest: 341 cells) |
| 259-268 | 18 | Dense financial notes |

### Largest Tables in Document

| Page | Cells | Description |
|------|-------|-------------|
| 375 | 341 | Index reference table |
| 188 | 309 | Financial data |
| 189 | 309 | Financial data |
| 392 | 335 | Summary table |
| 287 | 268 | Detailed breakdown |

---

## Benchmark 3: Structure Analysis

### What We Measure

- **Heading Preservation**: Are headings marked as headings?
- **List Preservation**: Are lists structured correctly?
- **Figure Detection**: Are images/figures marked?

### Structure Elements in Document

| Element | Total Count | Pages with Element |
|---------|-------------|-------------------|
| Headings | ~450 | ~200 |
| List Items | ~800 | ~120 |
| Figures | 217 | 183 |

### Heading Distribution

Landing AI marks headings using markdown (`##`, `###`) and detects ALL-CAPS headings.

| Heading Type | Approx Count |
|--------------|--------------|
| Section headers (##) | ~150 |
| Subsection headers (###) | ~200 |
| ALL-CAPS titles | ~100 |

### Figure Distribution

| Section | Pages | Figures | Avg/Page |
|---------|-------|---------|----------|
| Front Matter (1-16) | 16 | 4 | 0.25 |
| Management Report (17-105) | 89 | 52 | 0.58 |
| Governance (106-183) | 78 | 28 | 0.36 |
| Financial Statements (184-243) | 60 | 15 | 0.25 |
| Notes (244-341) | 98 | 32 | 0.33 |
| Back Matter (342-403) | 62 | 86 | 1.39 |

### Structure Challenges

1. **Heading detection** - Distinguishing headings from bold text
2. **List identification** - Bullets vs dashes vs numbered
3. **Figure markers** - Different extractors use different formats
4. **Paragraph breaks** - Consistent separation

---

## Document Sections Overview

| Section | Pages | Type | Tables | Key Content |
|---------|-------|------|--------|-------------|
| Cover & TOC | 1-4 | Mixed | 7 | Title, contents |
| Executive Board | 5-9 | Narrative | 0 | Leadership intro |
| Supervisory Report | 10-14 | Mixed | 4 | Board activities |
| Share Info | 15-16 | Narrative | 0 | Stock information |
| Management Report | 17-105 | Mixed | 45 | Business analysis |
| Governance | 106-183 | Mixed | 52 | Corporate governance |
| Financial Statements | 184-243 | Table-Heavy | 35 | Core financials |
| Notes | 244-341 | Mixed | 120 | Detailed notes |
| Back Matter | 342-403 | Mixed | 48 | Index, supplementary |

---

## Test Page Recommendations

### Quick Validation (10 pages)

| Page | Type | Tables | Why Include |
|------|------|--------|-------------|
| 3 | TOC | 2 | Large table of contents |
| 10 | Mixed | 1 | Attendance table with merged cells |
| 33 | Mixed | 2 | Multiple tables |
| 79 | Narrative | 0 | Dense text, no tables |
| 114 | Table-Heavy | 1 | Financial table |
| 163 | Mixed | 1 | Large table (245 cells) |
| 217 | Table-Heavy | 1 | Financial statement |
| 240 | Mixed | 2 | Income statement |
| 260 | Mixed | 4 | Most tables on single page |
| 375 | Mixed | 1 | Largest table (341 cells) |

### Comprehensive Test (50 pages)

**Narrative pages** (test text extraction):
7, 18, 29, 68, 79, 97, 153, 169, 200, 252, 281, 346

**Mixed pages** (test text + tables):
10, 27, 33, 43, 55, 89, 103, 118, 145, 164, 199, 229, 268, 295, 320, 329

**Table-heavy pages** (test table accuracy):
114, 121, 130, 133, 148, 152, 174, 177, 217, 233, 355, 380, 383

**TOC pages** (test structure):
3, 17, 42, 66, 105, 192, 224, 351, 373

---

## Summary: What Each Benchmark Tests

### Benchmark 1: Text Content

| Test Aspect | Document Characteristic |
|-------------|------------------------|
| Word extraction | 278,856 words across 403 pages |
| Reading order | Multi-column layouts present |
| Completeness | Every word should be captured |
| Accuracy | No hallucinated content |

### Benchmark 2: Table Extraction

| Test Aspect | Document Characteristic |
|-------------|------------------------|
| Detection | 311 tables to find |
| Structure | 12.8 avg rows, 4.8 avg columns |
| Merged cells | ~65% of tables have merges |
| Cell accuracy | 20,727 cells to verify |

### Benchmark 3: Structure

| Test Aspect | Document Characteristic |
|-------------|------------------------|
| Headings | ~450 headings to detect |
| Lists | ~800 list items |
| Figures | 217 figure markers |
| Paragraphs | Proper text separation |

---

## Conclusion

The Lufthansa Annual Report 2024 provides a rigorous test case:

- **44% narrative pages** → Tests pure text extraction
- **56% pages with tables** → Tests table detection and accuracy
- **311 tables** → Significant structured data
- **217 figures** → Visual element handling

The three independent benchmarks ensure we understand exactly what each extractor does well:

| If extractor scores high on... | It means... |
|-------------------------------|-------------|
| Text Content | Good at capturing raw information |
| Table Extraction | Good at structured data |
| Structure | Good at preserving formatting |

No single "winner" - different use cases need different strengths.

---

*Analysis based on Landing AI (E06) extraction as ground truth reference.*
