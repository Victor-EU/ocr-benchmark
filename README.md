# OCR Benchmark

A comprehensive OCR benchmark system comparing 9 extractors on financial documents using blind LLM-as-judge evaluation with cross-judge bias prevention.

## Features

- **9 OCR Extractors**: PyMuPDF, Tesseract, Docling, PaddleOCR-VL, LlamaParse, Landing AI, GPT-4o, Gemini Flash, Gemini Pro
- **Blind Evaluation**: Anonymous IDs prevent judge bias
- **Cross-Judge Rules**: Extractors are not judged by their own LLM family
- **5 Evaluation Dimensions**: Text completeness, accuracy, table extraction, layout, structure
- **Comprehensive Reporting**: HTML dashboard with charts and rankings

## Quick Start

```bash
# Setup
cd "/Users/victor/Downloads/OCR benchmark"
pip install -r requirements.txt
cp .env.template .env
# Edit .env with your API keys

# Run full pipeline
python scripts/run_full_pipeline.py --pdf "Lufthansa annual report.pdf"

# View results
open results/*/report/report.html
```

## Project Structure

```
OCR benchmark/
├── configs/                    # Configuration files
│   └── benchmark_config.yaml   # Main benchmark configuration
├── datasets/                   # Prepared datasets
├── src/                        # Source code
│   ├── config/                 # Configuration loading
│   ├── models/                 # Data models
│   ├── extractors/             # 9 OCR extractors
│   ├── blinding/               # Anonymization system
│   ├── judges/                 # LLM judges
│   ├── aggregation/            # Scoring system
│   └── reporting/              # Report generation
├── scripts/                    # Pipeline scripts
├── results/                    # Benchmark results
└── tests/                      # Unit tests
```

## Pipeline Steps

1. **Prepare Dataset**: Convert PDF to images and extract reference text
2. **Run Extractions**: Execute all enabled extractors
3. **Anonymize**: Assign anonymous IDs and sanitize content
4. **Run Judging**: Evaluate with GPT-4o and Gemini judges
5. **Reveal and Score**: Apply cross-judge weighting and rank
6. **Generate Report**: Create HTML dashboard

## Cross-Judge Rules

| Extractor | GPT Judge | Gemini Judge |
|-----------|-----------|--------------|
| E07 (GPT-4o) | **EXCLUDED** | 1.0 weight |
| E09 (Gemini Pro) | 1.0 weight | **EXCLUDED** |
| E08 (Gemini Flash) | 1.0 weight | 0.5 weight |
| Others | 1.0 weight | 1.0 weight |

## Configuration

Edit `configs/benchmark_config.yaml` to:
- Enable/disable extractors
- Configure judge models
- Adjust evaluation weights
- Set rate limits

## Environment Variables

Required API keys in `.env`:
- `OPENAI_API_KEY` - For GPT-4o extractor and judge
- `GOOGLE_API_KEY` - For Gemini extractors and judge
- `LLAMA_CLOUD_API_KEY` - For LlamaParse
- `LANDINGAI_API_KEY` - For Landing AI
- `BENCHMARK_ENCRYPTION_KEY` - For encrypting mappings

## Running Tests

```bash
pytest tests/ -v
```

## License

MIT
