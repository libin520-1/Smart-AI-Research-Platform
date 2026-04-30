"""
Smart AI Research & Productivity Platform - Configuration
AI Productivity Platform Configuration
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class AIConfig:
    """Central configuration for the AI platform."""

    # Model settings
    model_name: str = "deepseek-v4-pro"
    embedding_model: str = "text-embedding-3-large"
    max_tokens: int = 4096
    temperature: float = 0.7

    # Document processing
    supported_formats: List[str] = field(default_factory=lambda: [
        ".pdf", ".txt", ".md", ".docx", ".html", ".json", ".csv"
    ])
    max_file_size_mb: int = 50
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Knowledge base
    vector_db_path: str = "./data/vector_store"
    kb_index_name: str = "research_knowledge_base"
    top_k_retrieval: int = 5
    similarity_threshold: float = 0.75

    # Output paths
    output_dir: str = "./sample_output"
    export_formats: List[str] = field(default_factory=lambda: [
        "json", "markdown", "html", "pdf"
    ])

    # Platform features
    enable_document_analysis: bool = True
    enable_code_generation: bool = True
    enable_research_assistant: bool = True
    enable_knowledge_graph: bool = True
    enable_multi_language: bool = True
    enable_citation_tracking: bool = True


@dataclass
class ProjectInfo:
    """Project metadata."""
    name: str = "Smart AI Research & Productivity Platform"
    version: str = "2.0.0"
    author: str = "AI Innovation Team"
    program: str = "AI Innovation Project 2026"
    description: str = (
        "A comprehensive AI-powered platform integrating document analysis, "
        "knowledge retrieval, intelligent Q&A, and automated research capabilities. "
        "Demonstrates practical AI applications in productivity enhancement."
    )


config = AIConfig()
project_info = ProjectInfo()
