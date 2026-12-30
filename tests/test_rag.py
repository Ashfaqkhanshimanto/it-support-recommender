import numpy as np
import pytest

from rag import SemanticRetriever, answer_with_sources

VPN = {"id": "G01", "title": "VPN", "symptoms": "Drops", "steps": ["Check connection", "Reopen the VPN app"]}
PRINTER = {"id": "G08", "title": "Printer", "symptoms": "Printer offline", "steps": ["Check power"]}


class FakeClient:
    def __init__(self, draft=None):
        self.draft = draft

    def embed(self, texts):
        return np.array([[1.0, 0.0] if "vpn" in t.lower() else [0.0, 1.0] for t in texts])

    def generate(self, question, guides):
        return self.draft


def test_semantic_retrieval_returns_relevant_guide():
    results = SemanticRetriever([VPN, PRINTER], FakeClient()).search("my vpn tunnel is down", top_k=1)
    assert results[0]["id"] == "G01"


def test_rag_answer_requires_real_source_and_preserves_steps_in_model_order():
    result = answer_with_sources("VPN drops", [VPN, PRINTER],
        FakeClient({"source": "G01", "step_numbers": [2, 1]}))
    assert result["generated"] and result["source_id"] == "G01"
    assert "1. Reopen the VPN app" in result["answer"]
    assert "2. Check connection" in result["answer"]


@pytest.mark.parametrize("draft", [
    {"source": "G99", "step_numbers": [1]},
    {"source": "G01", "step_numbers": ["Disable company protections"]},
    {"source": "G01", "step_numbers": [9]},
    {"source": "G01", "step_numbers": [1, 1]},
    {"source": "G01", "step_numbers": []},
    {"source": "G01", "step_numbers": [3]},
    None,
])
def test_unverifiable_answers_are_not_displayed(draft):
    result = answer_with_sources("VPN drops", [VPN, PRINTER], FakeClient(draft))
    assert not result["generated"] and result["source_id"] is None
    assert "did not return verifiable steps" in result["answer"]
    assert result["sources"] == [VPN, PRINTER]


def test_model_can_decline():
    result = answer_with_sources("Uncovered", [VPN], FakeClient({"source": "NONE", "step_numbers": []}))
    assert not result["generated"] and "found no guide" in result["answer"]


def test_no_sources_does_not_call_generator():
    assert not answer_with_sources("VPN trouble", [], None)["sources"]


def test_low_semantic_score_skips_generation_but_preserves_sources():
    docs = [{**VPN, "score": 0.19}]
    result = answer_with_sources("Travel reimbursement", docs, None)
    assert "No guide matched closely enough" in result["answer"]
    assert result["sources"] == docs


def test_empty_question():
    with pytest.raises(ValueError):
        answer_with_sources("   ", [VPN], None)
