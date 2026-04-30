"""
Smart AI Research & Productivity Platform - Utilities
"""

import hashlib
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def sanitize_filename(filename: str) -> str:
    """Clean filename for cross-platform compatibility."""
    return re.sub(r'[<>:"/\\|?*]', '_', filename).strip()


def compute_file_hash(filepath: str, algorithm: str = "sha256") -> str:
    """Compute file hash for deduplication and verification."""
    h = hashlib.new(algorithm)
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Split text into overlapping chunks for processing."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        # Try to break at sentence boundary
        if end < len(text):
            last_period = chunk.rfind("。")
            last_newline = chunk.rfind("\n")
            break_point = max(last_period, last_newline)
            if break_point > chunk_size // 2:
                end = start + break_point + 1

        chunks.append(text[start:end].strip())
        start = end - overlap

    return [c for c in chunks if c]


def extract_keywords(text: str, top_n: int = 10) -> List[Tuple[str, float]]:
    """Extract key terms with relevance scores using TF-IDF-like approach."""
    from collections import Counter
    import math

    # Tokenize and clean
    words = re.findall(r'[一-鿿]|[a-zA-Z]{2,}', text.lower())

    # Count term frequencies
    word_freq = Counter(words)

    # Simple TF scoring (normalized)
    total = sum(word_freq.values()) or 1
    keywords = [(word, count / total) for word, count in word_freq.most_common(top_n * 2)]

    # Filter stopwords
    stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
                 'would', 'could', 'should', 'may', 'might', 'can', 'shall',
                 'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from',
                 'and', 'or', 'not', 'but', 'if', 'then', 'else', 'when',
                 'this', 'that', 'these', 'those', 'it', 'its', 'we', 'they'}
    keywords = [(w, s) for w, s in keywords if w not in stopwords]

    return keywords[:top_n]


def format_timestamp(ts: Optional[float] = None, fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    """Format timestamp for display."""
    return datetime.fromtimestamp(ts or time.time()).strftime(fmt)


def save_json(data: Any, filepath: str, indent: int = 2) -> None:
    """Save data as formatted JSON."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def load_json(filepath: str) -> Any:
    """Load data from JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def calculate_confidence(scores: List[float], method: str = "weighted") -> float:
    """Calculate aggregate confidence score from multiple signals."""
    if not scores:
        return 0.0

    if method == "weighted":
        weights = [0.5 ** i for i in range(len(scores))]
        total_weight = sum(weights)
        return sum(s * w for s, w in zip(scores, weights)) / total_weight
    elif method == "geometric":
        product = 1.0
        for s in scores:
            product *= max(s, 0.001)
        return product ** (1.0 / len(scores))
    else:
        return sum(scores) / len(scores)


def generate_id(prefix: str = "doc") -> str:
    """Generate a unique identifier."""
    import uuid
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


STATUS_MESSAGES = {
    "zh": {
        "processing": "正在处理...",
        "complete": "处理完成",
        "error": "处理出错",
        "analyzing": "正在分析文档...",
        "retrieving": "正在检索知识...",
        "generating": "正在生成报告...",
    },
    "en": {
        "processing": "Processing...",
        "complete": "Processing complete",
        "error": "Processing error",
        "analyzing": "Analyzing document...",
        "retrieving": "Retrieving knowledge...",
        "generating": "Generating report...",
    }
}


def get_status_message(key: str, lang: str = "zh") -> str:
    """Get localized status message."""
    return STATUS_MESSAGES.get(lang, STATUS_MESSAGES["en"]).get(key, key)
