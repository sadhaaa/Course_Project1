"""
Tests for the RAG layer: a real ChromaDB store with a small offline embedder (word counts over a
fixed vocabulary), so no model download is needed. `python -m rag.check` covers the real model.
"""
import re

import pytest

from agents.test_design_agent import TestDesignAgent
from config import config
from pipeline import AgenticQAPipeline
from rag import KnowledgeBase, format_context
from state import create_initial_state

VOCAB = ["password", "characters", "login", "lock", "upload", "file", "transfer", "amount"]


def embed(texts):
    vectors = []
    for text in texts:
        words = re.findall(r"[a-z]+", text.lower())
        vectors.append([words.count(v) for v in VOCAB] + [0.1])
    return vectors


REQS = [
    {"id": "REQ-001", "description": "The password shall have 8 to 64 characters.", "category": "Security"},
    {"id": "REQ-002", "description": "The password shall contain special characters.", "category": "Security"},
    {"id": "REQ-003", "description": "The user may upload a file.", "category": "Functional"},
]
CASE = {"id": "TC-001", "requirement_id": "REQ-001", "title": "Reject 7 character password", "type": "Boundary",
        "technique": "Boundary Value Analysis", "test_data": {"password": "Ab1!xyz"}, "tier": 1}


@pytest.fixture
def kb(tmp_path):
    return KnowledgeBase(str(tmp_path / "db"), embed)


def test_retrieves_related_requirement_but_never_itself(kb):
    kb.add_requirements(REQS, "doc")
    context = kb.retrieve(REQS)
    assert [h["text"] for h in context["REQ-001"]["related_requirements"]] == [REQS[1]["description"]]
    assert "REQ-003" not in context  # nothing close enough


def test_same_requirement_in_other_documents_is_not_returned_as_related(kb):
    for source in ("a", "b", "c"):
        kb.add_requirements(REQS, source)
    hits = kb.retrieve(REQS[:1])["REQ-001"]["related_requirements"]
    assert [h["text"] for h in hits] == [REQS[1]["description"]]


def test_indexing_twice_stores_no_duplicates(kb):
    for _ in range(2):
        kb.add_requirements(REQS + REQS, "doc")
        kb.add_test_cases([CASE, CASE], REQS, "doc")
    assert kb.requirements.count() == 3
    assert kb.test_cases.count() == 1


def test_past_test_case_survives_reopening_the_store(tmp_path):
    KnowledgeBase(str(tmp_path), embed).add_test_cases([CASE], REQS, "old doc")
    query = [{"id": "NEW-1", "description": "A password needs at least 10 characters."}]
    hit = KnowledgeBase(str(tmp_path), embed).retrieve(query)["NEW-1"]["past_test_cases"][0]
    assert hit["source"] == "old doc"
    assert hit["example"]["test_data"] == {"password": "Ab1!xyz"}
    assert "id" not in hit["example"]


def test_empty_store_gives_no_context(kb):
    assert kb.retrieve(REQS) == {}
    assert format_context({}, ["REQ-001"]) == ""


@pytest.mark.asyncio
async def test_retrieved_context_reaches_the_llm_prompt(kb, monkeypatch):
    kb.add_test_cases([CASE], REQS, "old doc")
    agent, prompts = TestDesignAgent(), []

    async def fake_llm(prompt, mock_fallback=None, **_):
        prompts.append(prompt)
        return mock_fallback()

    monkeypatch.setattr(agent, "call_llm", fake_llm)
    state = create_initial_state("x", "https://demo.example.com")
    state["validated_requirements"] = REQS
    state["rag_context"] = kb.retrieve(REQS)
    await agent.invoke(state)
    assert "Reject 7 character password" in prompts[0]


@pytest.mark.asyncio
async def test_pipeline_nodes_store_then_retrieve(kb, monkeypatch):
    monkeypatch.setattr(config, "RAG_ENABLED", True)
    pipeline = AgenticQAPipeline(knowledge_base=kb)
    state = create_initial_state("x", "https://demo.example.com")
    state["validated_requirements"] = REQS
    state["approved_test_cases"] = [CASE]

    first = (await pipeline._node_retrieve_context(state))["rag_context"]
    assert first["REQ-001"]["past_test_cases"] == []
    pipeline._remember_test_cases(state)
    second = (await pipeline._node_retrieve_context(state))["rag_context"]
    assert second["REQ-001"]["past_test_cases"][0]["example"]["title"] == CASE["title"]


@pytest.mark.asyncio
async def test_broken_store_does_not_stop_the_run(monkeypatch):
    class Broken:
        def add_requirements(self, *_):
            raise RuntimeError("model download failed")

    monkeypatch.setattr(config, "RAG_ENABLED", True)
    state = create_initial_state("x", "https://demo.example.com")
    state["validated_requirements"] = REQS
    assert await AgenticQAPipeline(knowledge_base=Broken())._node_retrieve_context(state) == {"rag_context": {}}
