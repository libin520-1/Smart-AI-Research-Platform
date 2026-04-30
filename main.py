"""
Smart AI Research & Productivity Platform - Main Entry Point
AI Innovation Project 2026

Usage:
    python main.py                    # Interactive mode
    python main.py --demo             # Run demonstration
    python main.py --analyze <file>   # Analyze a document
    python main.py --report <topic>   # Generate research report
"""

import argparse
import sys
from pathlib import Path

from config import project_info, config
from ai_engine import AIEngine
from document_analyzer import DocumentAnalyzer
from knowledge_base import KnowledgeBase
from utils import save_json, format_timestamp


class PlatformCLI:
    """Command-line interface for the AI platform."""

    def __init__(self):
        self.engine = AIEngine()
        self.analyzer = DocumentAnalyzer()

    def print_banner(self):
        """Display platform banner."""
        print(f"""
╔══════════════════════════════════════════════════════════╗
║  {project_info.name}
║  Version: {project_info.version}
║  {project_info.program}
║  {project_info.description[:60]}...
╚══════════════════════════════════════════════════════════╝
""")

    def run_demo(self):
        """Run comprehensive demonstration."""
        print("\n" + "=" * 60)
        print("  🚀 AI 平台功能演示")
        print("=" * 60 + "\n")

        # Demo 1: Document Analysis
        print("📄 [演示 1/5] 文档智能分析...")
        self._demo_document_analysis()

        # Demo 2: Knowledge Base
        print("\n📚 [演示 2/5] 知识库检索...")
        self._demo_knowledge_base()

        # Demo 3: Intelligent Q&A
        print("\n💬 [演示 3/5] 智能问答...")
        self._demo_qa()

        # Demo 4: Research Report
        print("\n📊 [演示 4/5] 研究报告生成...")
        self._demo_report()

        # Demo 5: Platform Stats
        print("\n📈 [演示 5/5] 平台统计...")
        self._demo_stats()

        print("\n" + "=" * 60)
        print("  ✅ 演示完成！所有功能正常运行。")
        print("=" * 60 + "\n")

    def _demo_document_analysis(self):
        """Demo document analysis capability."""
        # Create sample content for demonstration
        sample_content = """# AI技术在智能设备中的应用与展望

## 摘要
随着人工智能技术的快速发展，AI在智能设备领域的应用日益广泛。
从AIoT生态到各类智能终端，AI正在深刻改变人们的生活方式。

## 技术架构
现代AI智能设备通常采用端云协同架构，在本地进行实时推理，
在云端完成复杂模型训练。这种架构兼顾了性能和隐私保护。

## 核心能力
1. 自然语言处理：语音助手、智能翻译
2. 计算机视觉：场景识别、图像增强
3. 推荐系统：个性化内容推荐
4. 预测分析：用户行为预测、能耗优化

## 应用场景
AI技术在智能家居、可穿戴设备、智能汽车等领域都有广泛应用。
AI引擎已支持超过100种智能场景。

## 未来趋势
边缘计算、联邦学习、多模态AI将成为下一个技术爆发点。
AI与IoT的深度融合将创造更多可能性。
"""
        # Save sample and analyze
        sample_path = "D:/AI_WorkSpace/sample_output/sample_doc.md"
        Path(sample_path).parent.mkdir(parents=True, exist_ok=True)
        with open(sample_path, "w", encoding="utf-8") as f:
            f.write(sample_content)

        result = self.analyzer.analyze_file(sample_path)
        self.engine.knowledge_base.add_document(
            title=result.title,
            content=sample_content,
            source=sample_path,
            category="人工智能",
        )

        print(f"   标题: {result.title}")
        print(f"   字数: {result.word_count} | 段落: {result.paragraph_count}")
        print(f"   阅读时间: ~{result.reading_time_minutes} 分钟")
        print(f"   语言: {'中文' if result.language == 'zh' else 'English'}")
        print(f"   主题: {', '.join(t[0] for t in result.topics)}")
        print(f"   复杂度: {result.complexity_score} ({result.readability_level})")
        print(f"   情感倾向: {result.sentiment['overall_score']:.2f}")

        # Export result
        export_path = "D:/AI_WorkSpace/sample_output/analysis_report.json"
        save_json({
            "analysis": result.export_result(self.analyzer, format="json"),
            "generated_at": format_timestamp(),
        }, export_path)
        print(f"   报告已保存: {export_path}")

    def _demo_knowledge_base(self):
        """Demo knowledge base retrieval."""
        kb = self.engine.knowledge_base

        # Add more sample documents
        topics = {
            "AI赋能战略": "各大科技公司坚持AI全面赋能战略，在手机、AIoT、汽车三大领域中深度应用AI技术。操作系统融合AI能力，打造人车家全生态智能体验。",
            "大语言模型技术": "大语言模型(LLM)是当前AI领域最重要的突破之一。基于Transformer架构，LLM展现出了强大的语言理解和生成能力，推动了AIGC的快速发展。",
            "AI伦理与安全": "AI技术发展的同时，数据隐私、算法公平、模型安全等问题也受到越来越多的关注。负责任的AI发展需要技术、法律、伦理的多方协同。",
        }

        for topic, content in topics.items():
            kb.add_document(
                title=topic,
                content=content,
                source="demo_knowledge",
                category="人工智能",
            )

        # Test search
        queries = ["AI在智能设备中的应用", "大语言模型的发展", "数据隐私保护"]
        for query in queries:
            results = kb.search(query, top_k=2)
            if results:
                best = results[0]
                print(f"   查询: {query}")
                print(f"   → 最相关: {best.document.title} (分数: {best.relevance_score:.3f})")

        stats = kb.get_statistics()
        print(f"\n   知识库统计: {stats['total_documents']} 文档, "
              f"{stats['total_characters']} 字符, "
              f"{stats['unique_terms']} 唯一词条")

    def _demo_qa(self):
        """Demo intelligent Q&A."""
        questions = [
            "AI技术如何赋能智能设备？",
            "大语言模型的核心优势是什么？",
            "如何在AI发展中保护用户隐私？",
        ]

        for q in questions:
            result = self.engine.query(q, use_kb=True)
            print(f"\n   ❓ {q}")
            # Print first 150 chars of answer
            answer_preview = result.answer.replace('\n', ' ')[:150]
            print(f"   💡 {answer_preview}...")
            print(f"   置信度: {result.confidence:.2%} | "
                  f"处理时间: {result.processing_time_ms:.1f}ms")

    def _demo_report(self):
        """Demo research report generation."""
        report = self.engine.generate_research_report(
            topic="AI在智能设备生态中的应用趋势",
            depth="comprehensive",
        )

        # Export report
        report_md = self.engine.export_report(report.report_id, format="markdown")
        report_path = "D:/AI_WorkSpace/sample_output/research_summary.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_md)

        report_json = self.engine.export_report(report.report_id, format="json")
        json_path = "D:/AI_WorkSpace/sample_output/research_report.json"
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(report_json)

        print(f"   报告标题: {report.title}")
        print(f"   章节数: {len(report.sections)}")
        print(f"   发现数: {len(report.findings)}")
        print(f"   参考文献: {len(report.references)}")
        print(f"   报告已保存至:")
        print(f"   - {report_path}")
        print(f"   - {json_path}")

    def _demo_stats(self):
        """Demo platform statistics."""
        stats = self.engine.get_platform_stats()

        print(f"   平台: {stats['platform']} v{stats['version']}")
        print(f"   模型: {stats['model']}")
        print(f"   已处理查询: {stats['queries_processed']}")
        print(f"   已生成报告: {stats['reports_generated']}")
        print(f"   已索引文档: {stats['documents_indexed']}")
        print(f"   知识库规模: {stats['knowledge_size_chars']} 字符")

        print(f"\n   活跃功能:")
        for feature, enabled in stats['features_active'].items():
            status = "✅" if enabled else "⬜"
            print(f"   {status} {feature}")

    def interactive_mode(self):
        """Run interactive Q&A session."""
        self.print_banner()
        print("输入问题开始交互，输入 'quit' 退出，输入 'stats' 查看统计\n")

        while True:
            try:
                query = input("🔍 请输入问题: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n再见！")
                break

            if not query:
                continue
            if query.lower() in ('quit', 'exit', 'q'):
                print("再见！")
                break
            if query.lower() == 'stats':
                stats = self.engine.get_platform_stats()
                print(f"\n平台统计: {stats['queries_processed']} 查询, "
                      f"{stats['reports_generated']} 报告, "
                      f"{stats['documents_indexed']} 文档\n")
                continue

            result = self.engine.query(query, use_kb=True)
            print(f"\n{result.answer}")
            print(f"\n(置信度: {result.confidence:.2%} | "
                  f"{result.processing_time_ms:.1f}ms)\n")


def main():
    parser = argparse.ArgumentParser(
        description=f"{project_info.name} - {project_info.program}",
    )
    parser.add_argument("--demo", action="store_true", help="运行功能演示")
    parser.add_argument("--analyze", type=str, help="分析指定文档")
    parser.add_argument("--report", type=str, help="生成指定主题的研究报告")
    parser.add_argument("--query", type=str, help="单次查询模式")

    args = parser.parse_args()
    cli = PlatformCLI()

    if args.demo:
        cli.run_demo()
    elif args.analyze:
        result = cli.analyzer.analyze_file(args.analyze)
        print(result.export_result(cli.analyzer, format="markdown"))
    elif args.report:
        cli.engine.knowledge_base.add_document(
            title=f"Research: {args.report}",
            content=f"Research context for: {args.report}",
            source="cli_input",
        )
        report = cli.engine.generate_research_report(args.report)
        print(cli.engine.export_report(report.report_id, format="markdown"))
    elif args.query:
        result = cli.engine.query(args.query, use_kb=True)
        print(f"\n{result.answer}\n")
    else:
        cli.interactive_mode()


if __name__ == "__main__":
    main()
