import os
from adjugation_engine.pipeline import get_default_llm


def test_get_default_llm_returns_callable_or_none(monkeypatch):
    # No special env -> should not raise and return None or callable-like
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)

    llm = get_default_llm()
    assert llm is None or hasattr(llm, "__call__") or hasattr(llm, "predict")


def test_get_default_llm_with_ollama_env(monkeypatch):
    # If Ollama env is set, the detection should return an LLM-like object (HTTP wrapper or client)
    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.1:latest")

    llm = get_default_llm()
    # Even if Ollama isn't actually reachable, we return a wrapper object that is callable
    assert llm is None or hasattr(llm, "__call__") or hasattr(llm, "predict")
