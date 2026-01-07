from pathlib import Path

from adjugation_engine.langgraph_adapter import (
    node_find_matching_files,
    node_collect_texts_from_paths,
    node_summarize_texts,
    run_sequential_graph,
)


def test_adapter_sequential(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    f1 = d / "a.txt"
    f2 = d / "b.txt"
    f1.write_text("Hello world. This file mentions apple and banana.")
    f2.write_text("Another file that mentions CAR and donkey.")

    files = node_find_matching_files("apple", d)
    assert any(p.name == "a.txt" for p in files)

    texts_map = node_collect_texts_from_paths(files)
    assert any("apple" in v for v in texts_map.values())

    summary = node_summarize_texts(texts_map, llm=None)
    # summary may be None if no LLM backend; it should not raise
    assert summary is None or isinstance(summary, str)

    # run end-to-end sequential runner
    summary2 = run_sequential_graph("apple", d)
    assert summary2 is None or isinstance(summary2, str)
