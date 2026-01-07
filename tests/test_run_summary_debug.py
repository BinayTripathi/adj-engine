import sys
from pathlib import Path
import importlib

from adjugation_engine import __package__


def test_run_summary_debug_prints_details(monkeypatch, capsys, tmp_path):
    # Create data dir and a file
    d = tmp_path / "data"
    d.mkdir()
    (d / "a.txt").write_text("hello world")

    # Monkeypatch summarize_for_query to raise an Ollama HTTP error
    mod = importlib.import_module("adjugation_engine.scripts.run_summary")

    def fake_summarize(query, base_dir):
        raise RuntimeError("HTTP 500 Internal Server Error. Body: {\"error\": \"bad model\"}")

    monkeypatch.setattr("adjugation_engine.scripts.run_summary.summarize_for_query", fake_summarize)

    monkeypatch.setenv("PYTEST_RUNNING", "1")

    # Simulate CLI args including --debug
    monkeypatch.setattr(sys, "argv", ["run_summary.py", "random", "--base-dir", str(d), "--debug"]) 

    # Run main
    mod.main()

    captured = capsys.readouterr()
    # Debug mode should print traceback and the error details
    assert "Error details:" in captured.out
    assert "500 Internal Server Error" in captured.out
    assert "bad model" in captured.out
