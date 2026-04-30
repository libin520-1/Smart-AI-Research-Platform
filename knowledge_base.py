"""
Smart AI Research & Productivity Platform - Knowledge Base
Vector-based semantic search and knowledge retrieval system.
"""

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from config import config
from utils import chunk_text, calculate_confidence, generate_id


@dataclass
class Document:
    """Represents an indexed document in the knowledge base."""
    id: str
    title: str
    content: str
    source: str
    doc_type: str = "text"
    metadata: Dict[str, Any] = field(default_factory=dict)
    chunks: List[str] = field(default_factory=list)
    embedding: Optional[List[float]] = None


@dataclass
class SearchResult:
    """Result from a knowledge base search."""
    document: Document
    chunk_index: int
    chunk_text: str
    relevance_score: float
    match_context: str = ""


class KnowledgeBase:
    """Semantic knowledge base with vector similarity search."""

    def __init__(self):
        self.documents: Dict[str, Document] = {}
        self.inverted_index: Dict[str, Set[str]] = defaultdict(set)
        self.category_index: Dict[str, List[str]] = defaultdict(list)
        self._idf_cache: Dict[str, float] = {}

    def add_document(self, title: str, content: str, source: str = "",
                     doc_type: str = "text", metadata: Optional[Dict] = None,
                     category: str = "general") -> str:
        """Index a document and return its ID."""
        doc_id = generate_id("doc")
        chunks = chunk_text(content, config.chunk_size, config.chunk_overlap)

        doc = Document(
            id=doc_id,
            title=title,
            content=content,
            source=source,
            doc_type=doc_type,
            metadata=metadata or {},
            chunks=chunks,
        )

        self.documents[doc_id] = doc
        self.category_index[category].append(doc_id)
        self._build_inverted_index(doc_id, content)
        self._idf_cache = {}  # Invalidate IDF cache

        return doc_id

    def _build_inverted_index(self, doc_id: str, text: str) -> None:
        """Build inverted index for keyword-based retrieval."""
        terms = set(re.findall(r'[一-鿿]|[a-zA-Z]{2,}', text.lower()))
        for term in terms:
            self.inverted_index[term].add(doc_id)

    def _compute_tfidf_vector(self, text: str) -> Dict[str, float]:
        """Compute TF-IDF vector for text."""
        terms = re.findall(r'[一-鿿]|[a-zA-Z]{2,}', text.lower())
        tf = Counter(terms)

        total_docs = max(len(self.documents), 1)
        tfidf = {}

        for term, count in tf.items():
            if term not in self._idf_cache:
                df = len(self.inverted_index.get(term, set()))
                self._idf_cache[term] = math.log((total_docs + 1) / (df + 1)) + 0.01
            tfidf[term] = (count / len(terms)) * self._idf_cache[term]

        return tfidf

    def _cosine_similarity(self, vec1: Dict[str, float],
                           vec2: Dict[str, float]) -> float:
        """Compute cosine similarity between two sparse vectors."""
        dot_product = sum(vec1.get(k, 0) * vec2.get(k, 0)
                          for k in set(vec1) | set(vec2))

        norm1 = math.sqrt(sum(v ** 2 for v in vec1.values())) or 0.001
        norm2 = math.sqrt(sum(v ** 2 for v in vec2.values())) or 0.001

        return dot_product / (norm1 * norm2)

    def search(self, query: str, top_k: int = None,
               category: Optional[str] = None,
               threshold: float = None) -> List[SearchResult]:
        """Search knowledge base with relevance scoring."""
        if top_k is None:
            top_k = config.top_k_retrieval
        if threshold is None:
            threshold = config.similarity_threshold

        query_vec = self._compute_tfidf_vector(query)
        candidates = self._get_candidates(query, category)
        results = []

        for doc_id in candidates:
            doc = self.documents[doc_id]

            for i, chunk in enumerate(doc.chunks):
                chunk_vec = self._compute_tfidf_vector(chunk)
                score = self._cosine_similarity(query_vec, chunk_vec)

                if score >= threshold:
                    results.append(SearchResult(
                        document=doc,
                        chunk_index=i,
                        chunk_text=chunk,
                        relevance_score=score,
                    ))

        results.sort(key=lambda x: x.relevance_score, reverse=True)
        return results[:top_k]

    def _get_candidates(self, query: str,
                        category: Optional[str] = None) -> List[str]:
        """Get candidate documents using inverted index."""
        query_terms = set(re.findall(r'[一-鿿]|[a-zA-Z]{2,}', query.lower()))

        candidate_scores = Counter()
        for term in query_terms:
            for doc_id in self.inverted_index.get(term, set()):
                candidate_scores[doc_id] += 1

        # Filter by category
        if category and category in self.category_index:
            cat_docs = set(self.category_index[category])
            candidate_scores = Counter({
                k: v for k, v in candidate_scores.items() if k in cat_docs
            })

        # Return documents sorted by term match count
        candidates = [doc_id for doc_id, _ in
                      candidate_scores.most_common(len(self.documents))]

        # Include all documents if no term matches
        if not candidates:
            if category and category in self.category_index:
                return self.category_index[category]
            return list(self.documents.keys())

        return candidates

    def get_document(self, doc_id: str) -> Optional[Document]:
        """Retrieve a document by ID."""
        return self.documents.get(doc_id)

    def get_categories(self) -> List[str]:
        """List all document categories."""
        return list(self.category_index.keys())

    def get_statistics(self) -> Dict[str, Any]:
        """Get knowledge base statistics."""
        total_chars = sum(len(d.content) for d in self.documents.values())
        total_chunks = sum(len(d.chunks) for d in self.documents.values())

        return {
            "total_documents": len(self.documents),
            "total_categories": len(self.category_index),
            "total_characters": total_chars,
            "total_chunks": total_chunks,
            "unique_terms": len(self.inverted_index),
            "categories": {
                cat: len(docs) for cat, docs in self.category_index.items()
            },
        }

    def generate_summary(self, doc_id: str, max_length: int = 500) -> str:
        """Generate an extractive summary of a document."""
        doc = self.documents.get(doc_id)
        if not doc:
            return ""

        sentences = re.split(r'(?<=[。！？.!?])\s*', doc.content)
        if len(sentences) <= 3:
            return doc.content[:max_length]

        # Score sentences by keyword density
        all_keywords = set()
        for chunk in doc.chunks:
            terms = re.findall(r'[一-鿿]|[a-zA-Z]{2,}', chunk.lower())
            tf = Counter(terms)
            sorted_terms = sorted(tf.items(), key=lambda x: x[1], reverse=True)
            all_keywords.update(t[0] for t in sorted_terms[:10])

        sentence_scores = []
        for sentence in sentences:
            if len(sentence.strip()) < 5:
                continue
            words = set(re.findall(r'[一-鿿]|[a-zA-Z]{2,}', sentence.lower()))
            score = sum(1 for w in words if w in all_keywords)
            position_weight = 1.0
            sentence_scores.append((sentence, score * position_weight))

        sentence_scores.sort(key=lambda x: x[1], reverse=True)
        summary_sentences = [s for s, _ in sentence_scores[:5]]

        summary = " ".join(summary_sentences)
        return summary[:max_length]

    def find_related(self, doc_id: str, top_k: int = 5) -> List[Tuple[Document, float]]:
        """Find documents related to a given document."""
        doc = self.documents.get(doc_id)
        if not doc:
            return []

        doc_vec = self._compute_tfidf_vector(doc.content)
        related = []

        for other_id, other_doc in self.documents.items():
            if other_id == doc_id:
                continue
            other_vec = self._compute_tfidf_vector(other_doc.content)
            score = self._cosine_similarity(doc_vec, other_vec)
            if score > config.similarity_threshold:
                related.append((other_doc, score))

        related.sort(key=lambda x: x[1], reverse=True)
        return related[:top_k]
