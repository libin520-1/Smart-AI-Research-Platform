# Smart AI Research & Productivity Platform

AI-powered research and productivity platform.

A comprehensive AI-powered platform integrating document analysis, knowledge retrieval, intelligent Q&A, and automated research report generation. Designed to demonstrate practical AI applications in productivity enhancement.

## Features

| Module | Description |
|--------|-------------|
| **Document Analysis** | Multi-format document parsing, keyword extraction, topic classification, sentiment analysis, complexity scoring |
| **Knowledge Base** | TF-IDF based semantic search with inverted index, category management, related document discovery |
| **Intelligent Q&A** | Intent classification (7 types), context-aware answer generation with confidence scoring |
| **Research Reports** | Automated report generation with section synthesis, findings extraction, and multi-format export |
| **Batch Processing** | Parallel document processing via ThreadPoolExecutor |

## Architecture

```
main.py              → CLI entry point (interactive, demo, analyze, report, query modes)
ai_engine.py         → Core AI engine (query processing, intent classification, answer generation)
document_analyzer.py → Document analysis (NLP, entity extraction, topic classification)
knowledge_base.py    → Knowledge base (TF-IDF vectors, inverted index, semantic search)
config.py            → Configuration (model settings, feature flags, output paths)
utils.py             → Utilities (text chunking, keyword extraction, confidence calculation)
```

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd AI_WorkSpace

# (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# No external dependencies required - uses Python standard library only
```

**Requirements:** Python 3.9+

## Usage

```bash
# Interactive Q&A mode
python main.py

# Run full feature demonstration
python main.py --demo

# Analyze a document
python main.py --analyze path/to/document.md

# Generate a research report
python main.py --report "AI in Smart Devices"

# Single query mode
python main.py --query "How does AI empower IoT devices?"
```

## Project Structure

```
AI_WorkSpace/
├── main.py                # CLI entry point
├── ai_engine.py           # Core AI processing engine
├── document_analyzer.py   # Document analysis module
├── knowledge_base.py      # Knowledge retrieval system
├── config.py              # Configuration dataclasses
├── utils.py               # Utility functions
├── country_data.json      # World countries GeoJSON dataset
├── docs/                  # Technical documentation
├── presentation/          # Competition presentation materials
├── sample_output/         # Generated demo outputs
└── README.md
```

## Core Capabilities

### 1. Document Analysis
- Supports `.txt`, `.md`, `.json`, `.html`, `.py` and more
- Extracts: keywords, entities, topics, sentiment, complexity
- Chunked processing with configurable overlap

### 2. Knowledge Base
- Inverted index + TF-IDF vector search
- Cosine similarity relevance scoring
- Category-based filtering and related document discovery

### 3. Intelligent Q&A
- Intent classification (analysis, generation, question, comparison, summary, translation, code)
- Context-aware answer generation with 7 specialized answer templates
- Confidence scoring from multiple signals

### 4. Research Reports
- Multi-section report generation (background, findings, technical analysis, outlook)
- Multi-format export (Markdown, JSON)
- Automated finding synthesis and reference extraction

## Configuration

Edit `config.py` to customize:

| Setting | Default | Description |
|---------|---------|-------------|
| `model_name` | `deepseek-v4-pro` | AI model identifier |
| `chunk_size` | `1000` | Text chunk size for processing |
| `top_k_retrieval` | `5` | Number of search results |
| `similarity_threshold` | `0.75` | Minimum relevance score |

## About This Project

This project demonstrates how AI can be practically applied to enhance research productivity through:

- **End-to-end AI pipeline**: From document ingestion to intelligent Q&A
- **Modular architecture**: Each component is independently usable
- **Production-ready patterns**: Thread pools, caching, configurable thresholds
- **Real-world applicability**: Supports Chinese and English, multiple file formats
