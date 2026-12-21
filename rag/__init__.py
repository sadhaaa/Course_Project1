"""Retrieval-augmented generation: embeddings + vector store used to ground test design."""
from .knowledge_base import KnowledgeBase, format_context

__all__ = ["KnowledgeBase", "format_context"]
