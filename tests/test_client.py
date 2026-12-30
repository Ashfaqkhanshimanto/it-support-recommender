import numpy as np
import rag


def test_ollama_embedding_request_uses_embed_endpoint(monkeypatch):
    seen = {}
    class FakeResponse:
        def raise_for_status(self):
            pass
        def json(self):
            return {"embeddings": [[1.0, 0.0], [0.0, 1.0]]}
    def fake_post(url, json, timeout):
        seen.update(url=url, body=json)
        return FakeResponse()
    monkeypatch.setattr(rag.requests, "post", fake_post)
    arr = rag.OllamaClient().embed(["a", "b"])
    assert seen["url"].endswith("/api/embed")
    assert seen["body"]["model"] == "all-minilm"
    assert arr.shape == (2, 2)


def test_ollama_generation_uses_local_chat_endpoint(monkeypatch):
    seen = {}
    class FakeResponse:
        def raise_for_status(self):
            pass
        def json(self):
            return {"message": {"content": '{"source":"G01","step_numbers":[1]}'}}
    def fake_post(url, json, timeout):
        seen.update(url=url, body=json)
        return FakeResponse()
    monkeypatch.setattr(rag.requests, "post", fake_post)
    result = rag.OllamaClient().generate("a question", [{"id": "G01", "title": "VPN", "steps": ["Check connection"]}])
    assert seen["url"].endswith("/api/chat")
    assert seen["body"]["model"] == "qwen2.5:1.5b"
    assert result["source"] == "G01"
    assert seen["body"]["format"]["properties"]["source"]["enum"] == ["G01", "NONE"]
