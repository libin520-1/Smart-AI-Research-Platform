# 用户使用指南

## 快速开始

### 环境要求
- Python 3.9 及以上版本
- 无需安装第三方依赖

### 验证安装
```bash
python main.py --demo
```
正常运行将依次展示文档分析、知识库检索、智能问答、研究报告生成、平台统计五个功能。

## 功能详解

### 1. 交互式问答模式
```bash
python main.py
```
进入交互界面后，输入问题系统将自动：
- 识别问题意图（分析/生成/问答/对比/总结/翻译/代码）
- 检索知识库中最相关内容
- 生成带置信度评估的回答

输入 `stats` 查看平台统计，输入 `quit` 退出。

### 2. 文档分析
```bash
python main.py --analyze <文件路径>
```

支持格式：`.txt` `.md` `.json` `.html` `.py` `.js` `.ts` `.java` `.go` 等

输出内容：
- 文档基本信息（标题、字数、阅读时间）
- 关键词提取（Top-15）
- 主题分类（5大领域得分）
- 情感分析（正面/负面/中性）
- 复杂度评估（0-1分数 + 可读性等级）

### 3. 研究报告生成
```bash
python main.py --report "研究主题"
```

生成包含以下章节的完整报告：
- 研究背景与目标
- 核心发现
- 技术分析
- 应用场景与展望

同时以 Markdown 和 JSON 格式导出到 `sample_output/`。

### 4. 单次查询
```bash
python main.py --query "AI技术如何赋能智能设备？"
```

### 5. 批量处理
```python
from ai_engine import AIEngine

engine = AIEngine()
results = engine.batch_process([
    "docs/doc1.md",
    "docs/doc2.md",
    "docs/doc3.md",
])
print(f"处理完成: {results['processed']}/{results['total']}")
```

## 配置说明

编辑 `config.py` 中的 `AIConfig` 类：

```python
config = AIConfig(
    model_name="deepseek-v4-pro",      # AI模型名称
    chunk_size=1000,                     # 文本分块大小
    chunk_overlap=200,                   # 分块重叠量
    top_k_retrieval=5,                   # 检索结果数量
    similarity_threshold=0.75,           # 相似度阈值
    max_file_size_mb=50,                # 最大文件大小
)
```

## 功能开关

| 开关 | 默认值 | 说明 |
|------|--------|------|
| `enable_document_analysis` | True | 文档分析功能 |
| `enable_code_generation` | True | 代码生成功能 |
| `enable_research_assistant` | True | 研究助手功能 |
| `enable_knowledge_graph` | True | 知识图谱功能 |
| `enable_multi_language` | True | 多语言支持 |
| `enable_citation_tracking` | True | 引用追踪功能 |

## API 使用示例

### 文档分析
```python
from document_analyzer import DocumentAnalyzer

analyzer = DocumentAnalyzer()
result = analyzer.analyze_file("document.md")
print(f"标题: {result.title}")
print(f"主题: {result.topics}")
print(f"复杂度: {result.complexity_score}")
```

### 知识库操作
```python
from knowledge_base import KnowledgeBase

kb = KnowledgeBase()
kb.add_document(
    title="AI技术报告",
    content="AI技术正在快速发展...",
    source="research/ai_2026.md",
    category="人工智能",
)

results = kb.search("AI发展趋势", top_k=3)
for r in results:
    print(f"{r.document.title}: {r.relevance_score:.3f}")

print(kb.get_statistics())
```

### 研究助手
```python
from ai_engine import AIEngine

engine = AIEngine()

# 智能问答
result = engine.query("AI如何改变生产力？", use_kb=True)
print(result.answer)

# 研究报告
report = engine.generate_research_report(
    topic="AI在智能设备中的应用",
    depth="comprehensive",
)

# 导出报告
markdown = engine.export_report(report.report_id, format="markdown")
json_output = engine.export_report(report.report_id, format="json")
```
