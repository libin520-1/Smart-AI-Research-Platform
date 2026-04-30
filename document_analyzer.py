"""
Smart AI Research & Productivity Platform - Document Analyzer
Multi-format document processing with intelligent content extraction.
"""

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import config
from utils import chunk_text, compute_file_hash, extract_keywords, generate_id


@dataclass
class AnalysisResult:
    """Complete document analysis result."""
    doc_id: str
    file_path: str
    file_hash: str
    file_size: int

    # Content
    title: str = ""
    summary: str = ""
    language: str = "unknown"
    word_count: int = 0
    char_count: int = 0
    sentence_count: int = 0
    paragraph_count: int = 0
    reading_time_minutes: float = 0.0

    # Analysis
    keywords: List[Tuple[str, float]] = field(default_factory=list)
    entities: List[Dict[str, str]] = field(default_factory=list)
    topics: List[Tuple[str, float]] = field(default_factory=list)
    sentiment: Dict[str, float] = field(default_factory=dict)
    complexity_score: float = 0.0
    readability_level: str = "medium"

    # Structure
    sections: List[Dict[str, Any]] = field(default_factory=list)
    references: List[str] = field(default_factory=list)
    tables_detected: int = 0
    images_detected: int = 0

    # Metadata
    created_date: str = ""
    modified_date: str = ""
    author: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class DocumentAnalyzer:
    """Intelligent document analyzer with multi-dimensional analysis."""

    TOPIC_KEYWORDS = {
        "人工智能": ["机器学习", "深度学习", "神经网络", "自然语言处理", "计算机视觉",
                    "AI", "ML", "NLP", "CV", "大语言模型", "LLM"],
        "技术研发": ["算法", "架构", "系统设计", "性能优化", "API", "数据库",
                    "微服务", "云原生", "DevOps", "CI/CD"],
        "商业应用": ["产品", "市场", "用户", "商业模式", "增长", "变现",
                    "SaaS", "B2B", "B2C", "ROI"],
        "数据科学": ["数据分析", "数据挖掘", "统计分析", "可视化", "ETL",
                    "大数据", "Data Science", "SQL"],
        "学术研究": ["论文", "实验", "方法论", "文献综述", "假设", "结论",
                    "引用", "同行评审"],
    }

    def __init__(self):
        self.results_cache: Dict[str, AnalysisResult] = {}

    def analyze_file(self, file_path: str) -> AnalysisResult:
        """Perform comprehensive document analysis."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        content = self._read_file(file_path)
        file_hash = compute_file_hash(file_path)
        doc_id = generate_id("analysis")

        result = AnalysisResult(
            doc_id=doc_id,
            file_path=str(path.absolute()),
            file_hash=file_hash,
            file_size=path.stat().st_size,
        )

        # Content analysis
        result.title = self._extract_title(content, path.stem)
        result.language = self._detect_language(content)
        result.word_count = len(re.findall(r'\b\w+\b', content))
        result.char_count = len(content)
        result.paragraph_count = len(re.findall(r'\n\n+', content)) + 1
        sentences = re.split(r'[。！？.!?\n]+', content)
        result.sentence_count = len([s for s in sentences if s.strip()])
        result.reading_time_minutes = round(result.word_count / 300, 1)  # 300 wpm

        # Deep analysis
        result.keywords = extract_keywords(content, top_n=15)
        result.entities = self._extract_entities(content)
        result.topics = self._classify_topics(content)
        result.sentiment = self._analyze_sentiment(content)
        result.complexity_score = self._compute_complexity(content)
        result.readability_level = self._assess_readability(result.complexity_score)

        # Structure
        result.sections = self._detect_sections(content)
        result.references = self._extract_references(content)
        result.summary = self._generate_summary(content)

        # Metadata
        result.metadata = {
            "analyzer_version": "2.0.0",
            "processing_timestamp": "",
            "config": {
                "chunk_size": config.chunk_size,
                "extraction_method": "pattern_based",
            },
        }

        self.results_cache[doc_id] = result
        return result

    def _read_file(self, file_path: str) -> str:
        """Read file content with encoding detection."""
        path = Path(file_path)
        suffix = path.suffix.lower()

        if suffix in ['.txt', '.md', '.py', '.js', '.ts', '.html', '.css', '.java',
                       '.go', '.rs', '.cpp', '.c', '.h', '.json', '.xml', '.yaml', '.yml']:
            for encoding in ['utf-8', 'gbk', 'gb2312', 'latin-1']:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        return f.read()
                except (UnicodeDecodeError, UnicodeError):
                    continue
            raise ValueError(f"Cannot decode file: {file_path}")

        elif suffix == '.json':
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return json.dumps(data, ensure_ascii=False, indent=2)

        else:
            raise ValueError(f"Unsupported format: {suffix}")

    def _extract_title(self, content: str, fallback: str) -> str:
        """Extract document title from content."""
        lines = content.strip().split('\n')
        for line in lines[:10]:
            line = line.strip()
            if line.startswith('# '):
                return line[2:].strip()
            if len(line) > 5 and len(line) < 100 and not line.startswith('//'):
                return line
        return fallback

    def _detect_language(self, text: str) -> str:
        """Detect text language (Chinese vs English)."""
        chinese_chars = len(re.findall(r'[一-鿿]', text))
        english_words = len(re.findall(r'[a-zA-Z]+', text))
        total = chinese_chars + english_words or 1

        if chinese_chars / total > 0.3:
            return "zh"
        return "en"

    def _extract_entities(self, text: str) -> List[Dict[str, str]]:
        """Extract named entities from text."""
        entities = []

        # Extract URLs
        urls = re.findall(r'https?://[^\s<>"{}|\\^`\[\]]+', text)
        for url in urls[:10]:
            entities.append({"type": "URL", "value": url})

        # Extract email addresses
        emails = re.findall(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text)
        for email in emails[:10]:
            entities.append({"type": "EMAIL", "value": email})

        # Extract dates
        dates = re.findall(r'\d{4}[-/年]\d{1,2}[-/月]\d{1,2}[日]?', text)
        for date in dates[:10]:
            entities.append({"type": "DATE", "value": date})

        # Extract version numbers
        versions = re.findall(r'\bv?\d+\.\d+(?:\.\d+)?(?:-[a-zA-Z0-9]+)?\b', text)
        for ver in versions[:5]:
            entities.append({"type": "VERSION", "value": ver})

        # Extract Chinese person names (simple pattern)
        cn_names = re.findall(r'(?:作者|by|Author)[：:\s]*([一-鿿]{2,4})', text)
        for name in cn_names[:5]:
            entities.append({"type": "PERSON", "value": name})

        return entities

    def _classify_topics(self, text: str) -> List[Tuple[str, float]]:
        """Classify document into topic categories."""
        text_lower = text.lower()
        topic_scores = []

        for topic, keywords in self.TOPIC_KEYWORDS.items():
            score = 0
            matches = 0
            for kw in keywords:
                count = len(re.findall(re.escape(kw.lower()), text_lower))
                if count > 0:
                    matches += 1
                    score += count
            if matches > 0:
                topic_scores.append((topic, min(score / max(matches, 1), 1.0)))

        topic_scores.sort(key=lambda x: x[1], reverse=True)
        return topic_scores[:3]

    def _analyze_sentiment(self, text: str) -> Dict[str, float]:
        """Basic sentiment analysis using keyword matching."""
        positive_words = [
            "优秀", "出色", "创新", "突破", "成功", "优势", "领先", "高效",
            "excellent", "innovative", "breakthrough", "successful", "efficient",
            "powerful", "robust", "scalable", "optimal", "effective",
        ]
        negative_words = [
            "问题", "失败", "缺陷", "不足", "困难", "挑战", "风险", "落后",
            "problem", "failure", "defect", "insufficient", "difficult",
            "bug", "issue", "limitation", "drawback", "risk",
        ]

        text_lower = text.lower()
        pos_count = sum(len(re.findall(re.escape(w).lower(), text_lower))
                        for w in positive_words)
        neg_count = sum(len(re.findall(re.escape(w).lower(), text_lower))
                        for w in negative_words)

        total = max(pos_count + neg_count, 1)
        return {
            "positive": round(pos_count / total, 3),
            "negative": round(neg_count / total, 3),
            "neutral": round(1.0 - (pos_count + neg_count) / total, 3),
            "overall_score": round((pos_count - neg_count) / total, 3),
        }

    def _compute_complexity(self, text: str) -> float:
        """Compute text complexity score (0-1)."""
        sentences = re.split(r'[。！？.!?\n]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if not sentences:
            return 0.5

        # Average sentence length
        avg_words = sum(len(re.findall(r'\b\w+\b', s)) for s in sentences) / len(sentences)

        # Vocabulary richness
        words = re.findall(r'\b\w+\b', text.lower())
        unique_ratio = len(set(words)) / max(len(words), 1)

        # Complex word ratio (words > 10 chars)
        complex_ratio = sum(1 for w in words if len(w) > 10) / max(len(words), 1)

        complexity = (min(avg_words / 30, 1.0) * 0.4 +
                      (1 - unique_ratio) * 0.3 +
                      complex_ratio * 10 * 0.3)

        return round(min(complexity, 1.0), 3)

    def _assess_readability(self, complexity: float) -> str:
        """Map complexity score to readability level."""
        if complexity < 0.3:
            return "easy"
        elif complexity < 0.5:
            return "easy-medium"
        elif complexity < 0.65:
            return "medium"
        elif complexity < 0.8:
            return "medium-hard"
        else:
            return "hard"

    def _detect_sections(self, text: str) -> List[Dict[str, Any]]:
        """Detect document sections/headings."""
        sections = []
        lines = text.split('\n')

        for i, line in enumerate(lines):
            line = line.strip()
            if line.startswith('#'):
                level = len(line) - len(line.lstrip('#'))
                title = line.lstrip('#').strip()
                sections.append({
                    "level": level,
                    "title": title,
                    "line": i + 1,
                })
            elif (line.isupper() and len(line) > 3 and len(line) < 60 and
                  not line.startswith(('http', '//', '/*'))):
                sections.append({
                    "level": 1,
                    "title": line,
                    "line": i + 1,
                })

        return sections

    def _extract_references(self, text: str) -> List[str]:
        """Extract references and citations."""
        refs = []

        # URL references
        urls = re.findall(r'https?://[^\s<>"{}|\\^`\[\]]+', text)
        refs.extend(urls[:5])

        # Citation patterns [1], [Author, 2023]
        citations = re.findall(r'\[[\w\s,.\-()一-鿿]+\]', text)
        refs.extend(citations[:10])

        return list(set(refs))

    def _generate_summary(self, text: str) -> str:
        """Generate an extractive summary."""
        sentences = re.split(r'(?<=[。！？.!?])\s*', text)
        if len(sentences) <= 3:
            return text[:300]

        # Score sentences by position and keyword density
        keywords = extract_keywords(text, top_n=20)
        kw_set = {k for k, _ in keywords}
        scored = []

        for i, sent in enumerate(sentences):
            sent = sent.strip()
            if len(sent) < 10:
                continue

            words = set(re.findall(r'[一-鿿]|[a-zA-Z]{2,}', sent.lower()))
            kw_score = sum(1 for w in words if w in kw_set)
            pos_score = 1.0 / (1 + abs(i - len(sentences) // 3))  # Favor early sentences
            scored.append((sent, kw_score * 0.7 + pos_score * 0.3))

        scored.sort(key=lambda x: x[1], reverse=True)
        return " ".join(s[0] for s in scored[:3])[:500]

    def compare_documents(self, file1: str, file2: str) -> Dict[str, Any]:
        """Compare two documents and return similarity analysis."""
        r1 = self.analyze_file(file1)
        r2 = self.analyze_file(file2)

        # Keyword overlap
        kw1 = {k: v for k, v in r1.keywords}
        kw2 = {k: v for k, v in r2.keywords}
        common_kw = set(kw1.keys()) & set(kw2.keys())

        # Topic similarity
        topics1 = {t: s for t, s in r1.topics}
        topics2 = {t: s for t, s in r2.topics}
        common_topics = set(topics1.keys()) & set(topics2.keys())

        return {
            "document1": r1.title,
            "document2": r2.title,
            "keyword_overlap": len(common_kw),
            "keyword_overlap_ratio": round(
                len(common_kw) / max(len(kw1), len(kw2), 1), 3),
            "common_topics": list(common_topics),
            "complexity_diff": round(abs(r1.complexity_score - r2.complexity_score), 3),
            "sentiment_diff": round(
                abs(r1.sentiment["overall_score"] - r2.sentiment["overall_score"]), 3),
        }

    def export_result(self, result: AnalysisResult, format: str = "json") -> str:
        """Export analysis result to specified format."""
        data = {
            "doc_id": result.doc_id,
            "file_path": result.file_path,
            "title": result.title,
            "summary": result.summary,
            "language": result.language,
            "word_count": result.word_count,
            "char_count": result.char_count,
            "reading_time_minutes": result.reading_time_minutes,
            "keywords": [{"keyword": k, "score": round(s, 4)} for k, s in result.keywords],
            "topics": [{"topic": t, "score": round(s, 4)} for t, s in result.topics],
            "sentiment": result.sentiment,
            "complexity_score": result.complexity_score,
            "readability_level": result.readability_level,
            "sections_count": len(result.sections),
            "references_count": len(result.references),
        }

        if format == "json":
            return json.dumps(data, ensure_ascii=False, indent=2)
        elif format == "markdown":
            return self._to_markdown(result, data)
        else:
            return json.dumps(data, ensure_ascii=False, indent=2)

    def _to_markdown(self, result: AnalysisResult, data: Dict) -> str:
        """Convert analysis result to markdown."""
        md = f"""# 文档分析报告: {result.title}

## 基本信息
- **文件**: {result.file_path}
- **语言**: {'中文' if result.language == 'zh' else 'English'}
- **字数**: {result.word_count}
- **段落数**: {result.paragraph_count}
- **阅读时间**: {result.reading_time_minutes} 分钟

## 内容摘要
{result.summary}

## 主题分类
"""
        for topic, score in result.topics:
            md += f"- **{topic}**: {score:.2%}\n"

        md += f"\n## 情感分析\n"
        md += f"- 正面: {result.sentiment['positive']:.1%}\n"
        md += f"- 负面: {result.sentiment['negative']:.1%}\n"
        md += f"- 中性: {result.sentiment['neutral']:.1%}\n"

        md += f"\n## 复杂度\n"
        md += f"- 复杂度评分: {result.complexity_score}\n"
        md += f"- 可读性: {result.readability_level}\n"

        return md
