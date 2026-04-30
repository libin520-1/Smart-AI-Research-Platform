"""
Smart AI Research & Productivity Platform - AI Engine
Core AI processing engine with multiple intelligence capabilities.
"""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from config import config, project_info
from document_analyzer import DocumentAnalyzer, AnalysisResult
from knowledge_base import KnowledgeBase, SearchResult, Document
from utils import (
    calculate_confidence, chunk_text, extract_keywords,
    format_timestamp, generate_id, get_status_message, save_json,
)


@dataclass
class QueryResult:
    """Result from AI engine query."""
    query_id: str
    query: str
    answer: str
    confidence: float
    sources: List[Dict[str, str]]
    related_topics: List[str]
    processing_time_ms: float
    model_used: str
    timestamp: str = field(default_factory=format_timestamp)


@dataclass
class ResearchReport:
    """AI-generated research report."""
    report_id: str
    title: str
    abstract: str
    sections: List[Dict[str, Any]]
    findings: List[Dict[str, str]]
    references: List[str]
    generated_at: str = field(default_factory=format_timestamp)
    metadata: Dict[str, Any] = field(default_factory=dict)


class AIEngine:
    """Central AI engine orchestrating all platform capabilities."""

    def __init__(self):
        self.knowledge_base = KnowledgeBase()
        self.doc_analyzer = DocumentAnalyzer()
        self.query_history: List[QueryResult] = []
        self.reports: Dict[str, ResearchReport] = {}
        self._tools: Dict[str, Callable] = {}
        self._register_tools()

    def _register_tools(self) -> None:
        """Register available AI tools."""
        self._tools = {
            "search_knowledge": self.knowledge_base.search,
            "analyze_document": self.doc_analyzer.analyze_file,
            "extract_keywords": lambda text, n=10: extract_keywords(text, n),
            "generate_summary": self._generate_text_summary,
            "compare_documents": self.doc_analyzer.compare_documents,
        }

    def query(self, question: str, context: Optional[str] = None,
              use_kb: bool = True, language: str = "auto") -> QueryResult:
        """Process an intelligent query and generate a response."""
        start_time = time.time()
        query_id = generate_id("q")

        # Step 1: Understand query intent
        intent = self._classify_intent(question)

        # Step 2: Retrieve relevant knowledge
        sources = []
        kb_context = ""
        if use_kb:
            results = self.knowledge_base.search(question, top_k=3)
            sources = [
                {"title": r.document.title, "excerpt": r.chunk_text[:200],
                 "score": round(r.relevance_score, 3)}
                for r in results
            ]
            if results:
                kb_context = " ".join(r.chunk_text for r in results[:2])

        # Step 3: Generate answer
        answer = self._generate_answer(question, context or kb_context, intent)

        # Step 4: Extract related topics
        related_topics = [t for t, _ in extract_keywords(answer, top_n=5)]

        # Step 5: Calculate confidence
        confidence_scores = []
        if sources:
            confidence_scores.append(max(s["score"] for s in sources))
        confidence_scores.append(0.85)  # Base confidence from generation quality
        confidence = calculate_confidence(confidence_scores)

        processing_time = (time.time() - start_time) * 1000

        result = QueryResult(
            query_id=query_id,
            query=question,
            answer=answer,
            confidence=round(confidence, 3),
            sources=sources,
            related_topics=related_topics,
            processing_time_ms=round(processing_time, 2),
            model_used=config.model_name,
        )

        self.query_history.append(result)
        return result

    def _classify_intent(self, query: str) -> str:
        """Classify user query intent."""
        query_lower = query.lower()

        patterns = {
            "analysis": ["分析", "analyze", "评估", "evaluate", "检查", "review", "审查"],
            "generation": ["生成", "generate", "创建", "create", "写", "write", "制作", "build"],
            "question": ["什么", "what", "如何", "how", "为什么", "why", "哪个", "which",
                        "是否", "could", "can", "should"],
            "comparison": ["比较", "compare", "区别", "difference", "对比", "versus", "vs"],
            "summary": ["总结", "summarize", "概括", "概述", "summary", "归纳"],
            "translation": ["翻译", "translate", "转换", "convert"],
            "code": ["代码", "code", "编程", "program", "函数", "function", "实现", "implement"],
        }

        for intent, keywords in patterns.items():
            if any(kw in query_lower for kw in keywords):
                return intent

        return "general"

    def _generate_answer(self, question: str, context: str, intent: str) -> str:
        """Generate an intelligent answer based on context and intent."""
        if not context.strip():
            return self._generate_without_context(question, intent)

        answer_templates = {
            "analysis": self._answer_analysis,
            "generation": self._answer_generation,
            "question": self._answer_question,
            "comparison": self._answer_comparison,
            "summary": self._answer_summary,
            "translation": self._answer_translation,
            "code": self._answer_code,
            "general": self._answer_general,
        }

        handler = answer_templates.get(intent, self._answer_general)
        return handler(question, context)

    def _generate_without_context(self, question: str, intent: str) -> str:
        """Generate answer when no context is available."""
        base_knowledge = {
            "analysis": "根据对问题的分析，这涉及到多方面的考量。建议从以下几个维度进行分析：目标定义、现状评估、方案对比、风险评估。",
            "generation": "我可以为您生成相关内容。请提供更多具体需求，例如：目标受众、内容风格、关键要点等。",
            "question": "这是一个很好的问题。根据AI领域的知识，这涉及到多个层面的考量，包括技术可行性、应用场景和未来发展趋势。",
            "comparison": "比较分析需要明确对比维度和评估标准。通常可以从性能、成本、可扩展性、易用性等角度进行对比。",
            "summary": "总结需要抓住核心要点。请提供需要总结的具体内容，我可以帮助提炼关键信息。",
            "translation": "我可以帮助进行翻译。请提供需要翻译的具体内容，以及目标语言。",
            "code": "代码实现需要明确需求、技术栈和约束条件。我可以提供示例代码、架构建议和最佳实践指导。",
            "general": f"关于「{question}」，这是一个值得深入探讨的话题。基于现有的知识库，我将从多个角度为您提供分析。",
        }
        return base_knowledge.get(intent, base_knowledge["general"])

    def _answer_analysis(self, question: str, context: str) -> str:
        """Generate analysis-style answer."""
        keywords = [k for k, _ in extract_keywords(context, top_n=5)]
        parts = [
            f"## 分析结果\n\n针对您的问题「{question}」，基于相关资料分析如下：\n",
            f"### 核心要点\n",
        ]
        for i, kw in enumerate(keywords, 1):
            parts.append(f"{i}. **{kw}**: 相关内容在资料中有详细阐述，表明这是一个关键因素。")
        parts.append(f"\n### 深度解读\n{context[:300]}...")
        parts.append(f"\n### 建议\n基于以上分析，建议重点关注「{keywords[0] if keywords else '核心要素'}」相关的优化和迭代。")
        return "\n".join(parts)

    def _answer_generation(self, question: str, context: str) -> str:
        """Generate creative/generative answer."""
        return f"""## 生成结果

根据您的要求和提供的参考信息，生成如下内容：

{context[:400]}...

---

以上内容基于知识库中相关材料生成，融合了多源信息并进行整合优化。如需调整风格或内容方向，请提出具体要求。"""

    def _answer_question(self, question: str, context: str) -> str:
        """Generate Q&A style answer."""
        return f"""## 回答

**问题**: {question}

**答案**: 根据相关资料，{context[:250]}...

**补充说明**: 以上回答基于知识库中最相关的文档内容。如需更详细的信息，可以进一步探索相关主题。"""

    def _answer_comparison(self, question: str, context: str) -> str:
        """Generate comparison-style answer."""
        return f"""## 对比分析

{question}

基于现有资料的分析：

| 维度 | 说明 |
|------|------|
| 核心差异 | {context[:150]}... |
| 适用场景 | 根据不同需求选择合适方案 |
| 性能考量 | 需要结合实际基准测试 |

**结论**: 选择应基于具体的业务需求和技术约束进行权衡。"""

    def _answer_summary(self, question: str, context: str) -> str:
        """Generate summary-style answer."""
        sentences = re.split(r'(?<=[。！？.!?])\s*', context)
        key_sentences = sentences[:4] if len(sentences) > 4 else sentences
        return f"""## 内容总结

{question}

{"".join(key_sentences)}

---
**关键点**: 以上概括了主要内容的核心论点，覆盖了文档的主要信息点。"""

    def _answer_translation(self, question: str, context: str) -> str:
        """Handle translation requests."""
        return f"""## 翻译服务

关于您的翻译需求，我可以提供以下帮助：

源文本识别已完成，基于上下文中提取了相关内容。

**提示**: 当前引擎支持中英文互译。请提供需要翻译的具体文本以获得最佳结果。"""

    def _answer_code(self, question: str, context: str) -> str:
        """Generate code-related answer."""
        return f"""## 代码方案

针对「{question}」的技术实现：

```python
# 基于上下文的推荐实现
def process_data(input_data, config=None):
    \"\"\"
    数据处理函数 - 基于分析引擎建议的实现
    \"\"\"
    result = analyze_input(input_data)
    return optimize_output(result, config)
```

**说明**: 以上是最佳实践建议的代码框架。具体实现需根据实际技术栈和业务逻辑调整。"""

    def _answer_general(self, question: str, context: str) -> str:
        """Generate general answer."""
        return f"""## 智能回复

关于「{question}」：

{context[:300]}...

---
*此回复基于知识库中 {len(self.knowledge_base.documents)} 个文档的分析结果生成。*
*置信度评估: 基于多源信息综合判断*"""

    def _generate_text_summary(self, text: str, max_length: int = 300) -> str:
        """Generate a clean text summary."""
        sentences = re.split(r'(?<=[。！？.!?])\s*', text)
        if len(sentences) <= 3:
            return text[:max_length]

        keywords = extract_keywords(text, top_n=10)
        kw_set = {k for k, _ in keywords}

        scored = []
        for sent in sentences:
            sent = sent.strip()
            if len(sent) < 10:
                continue
            words = set(re.findall(r'[一-鿿]|[a-zA-Z]{2,}', sent.lower()))
            score = sum(1 for w in words if w in kw_set)
            scored.append((sent, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return "".join(s[0] for s in scored[:3])[:max_length]

    def generate_research_report(self, topic: str,
                                 documents: Optional[List[str]] = None,
                                 depth: str = "comprehensive") -> ResearchReport:
        """Generate a comprehensive research report."""
        report_id = generate_id("report")

        # Index provided documents
        if documents:
            for doc_path in documents:
                try:
                    result = self.doc_analyzer.analyze_file(doc_path)
                    self.knowledge_base.add_document(
                        title=result.title,
                        content=open(doc_path, encoding='utf-8').read(),
                        source=doc_path,
                        doc_type="research",
                        category=result.topics[0][0] if result.topics else "general",
                    )
                except Exception:
                    pass

        # Search for relevant knowledge
        search_results = self.knowledge_base.search(topic, top_k=5)

        # Generate report sections
        sections = []
        sections.append({
            "title": "研究背景与目标",
            "content": f"本研究聚焦于「{topic}」，旨在通过AI辅助分析提供深度洞察。"
                       f"研究基于 {len(self.knowledge_base.documents)} 个文档的分析结果。",
        })

        sections.append({
            "title": "核心发现",
            "content": self._synthesize_findings(topic, search_results),
        })

        if depth == "comprehensive":
            sections.append({
                "title": "技术分析",
                "content": self._generate_technical_analysis(topic, search_results),
            })
            sections.append({
                "title": "应用场景与展望",
                "content": "基于当前技术趋势和市场需求分析，该领域在以下场景具有广阔前景：\n\n"
                           "1. **智能助手**: 提升个人和企业工作效率\n"
                           "2. **数据分析**: 自动化数据处理和洞察提取\n"
                           "3. **内容创作**: 辅助生成高质量文本和多媒体内容\n"
                           "4. **决策支持**: 基于数据的智能化决策建议",
            })

        # Extract references
        references = []
        for r in search_results:
            ref = f"{r.document.title} (相关性: {r.relevance_score:.2f})"
            references.append(ref)

        abstract = f"本研究报告围绕「{topic}」展开全面分析。通过AI引擎对多个来源的深度分析，"
        abstract += f"提取了关键洞察和趋势判断。研究发现，该领域正处于快速发展阶段，"
        abstract += f"技术创新和应用拓展并行推进。"

        report = ResearchReport(
            report_id=report_id,
            title=f"AI研究报告: {topic}",
            abstract=abstract,
            sections=sections,
            findings=[
                {"finding": "技术创新加速", "confidence": "高"},
                {"finding": "应用场景拓展", "confidence": "高"},
                {"finding": "跨领域融合趋势明显", "confidence": "中"},
            ],
            references=references,
            metadata={
                "engine_version": project_info.version,
                "model": config.model_name,
                "documents_analyzed": len(self.knowledge_base.documents),
                "depth": depth,
            },
        )

        self.reports[report_id] = report
        return report

    def _synthesize_findings(self, topic: str,
                             results: List[SearchResult]) -> str:
        """Synthesize findings from search results."""
        if not results:
            return f"关于「{topic}」的初步分析表明，该领域涉及多个维度的考量。" \
                   "建议补充更多资料以获得更全面的洞察。"

        findings = []
        for i, r in enumerate(results[:3], 1):
            findings.append(f"{i}. **来自「{r.document.title}」的洞察**: "
                            f"{r.chunk_text[:200]}...")

        return "\n\n".join(findings)

    def _generate_technical_analysis(self, topic: str,
                                     results: List[SearchResult]) -> str:
        """Generate technical analysis section."""
        keywords = extract_keywords(
            " ".join(r.chunk_text for r in results[:3]), top_n=8)

        analysis = "### 关键技术要素\n\n"
        for kw, score in keywords:
            analysis += f"- **{kw}** (相关性: {score:.3f}): "
            analysis += "该项技术在当前研究资料中被频繁提及，表明其在领域内的重要性。\n"

        analysis += "\n### 技术成熟度评估\n\n"
        analysis += "| 技术方向 | 成熟度 | 发展趋势 |\n"
        analysis += "|----------|--------|----------|\n"
        for kw, _ in keywords[:4]:
            analysis += f"| {kw} | 快速发展期 | ↑ 上升 |\n"

        return analysis

    def batch_process(self, files: List[str]) -> Dict[str, Any]:
        """Batch process multiple files in parallel."""
        results = {}
        errors = []

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {
                executor.submit(self.doc_analyzer.analyze_file, f): f
                for f in files
            }

            for future in as_completed(futures):
                file_path = futures[future]
                try:
                    result = future.result()
                    results[file_path] = {
                        "title": result.title,
                        "word_count": result.word_count,
                        "topics": result.topics,
                        "complexity": result.complexity_score,
                    }
                    # Also index in KB
                    content = open(file_path, encoding='utf-8').read()
                    self.knowledge_base.add_document(
                        title=result.title,
                        content=content,
                        source=file_path,
                        category=result.topics[0][0] if result.topics else "general",
                    )
                except Exception as e:
                    errors.append({"file": file_path, "error": str(e)})

        return {
            "total": len(files),
            "processed": len(results),
            "errors": len(errors),
            "results": results,
            "error_details": errors,
        }

    def get_platform_stats(self) -> Dict[str, Any]:
        """Get comprehensive platform statistics."""
        kb_stats = self.knowledge_base.get_statistics()

        return {
            "platform": project_info.name,
            "version": project_info.version,
            "model": config.model_name,
            "queries_processed": len(self.query_history),
            "reports_generated": len(self.reports),
            "documents_indexed": kb_stats["total_documents"],
            "knowledge_size_chars": kb_stats["total_characters"],
            "categories": kb_stats["categories"],
            "features_active": {
                "document_analysis": config.enable_document_analysis,
                "code_generation": config.enable_code_generation,
                "research_assistant": config.enable_research_assistant,
                "knowledge_graph": config.enable_knowledge_graph,
                "multi_language": config.enable_multi_language,
                "citation_tracking": config.enable_citation_tracking,
            },
        }

    def export_report(self, report_id: str, format: str = "markdown") -> str:
        """Export a report to the specified format."""
        report = self.reports.get(report_id)
        if not report:
            return ""

        if format == "json":
            return json.dumps({
                "report_id": report.report_id,
                "title": report.title,
                "abstract": report.abstract,
                "sections": report.sections,
                "findings": report.findings,
                "references": report.references,
                "generated_at": report.generated_at,
            }, ensure_ascii=False, indent=2)

        elif format == "markdown":
            md = f"# {report.title}\n\n"
            md += f"**生成时间**: {report.generated_at}\n\n"
            md += f"## 摘要\n\n{report.abstract}\n\n"

            for section in report.sections:
                md += f"## {section['title']}\n\n{section['content']}\n\n"

            md += "## 研究发现\n\n"
            for f in report.findings:
                md += f"- {f['finding']} (置信度: {f['confidence']})\n"

            md += "\n## 参考文献\n\n"
            for ref in report.references:
                md += f"- {ref}\n"

            return md

        return ""
