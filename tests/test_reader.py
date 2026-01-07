import tempfile
from pathlib import Path

from adjugation_engine.reader import collect_texts, search_for_text_in_dir


def test_collect_texts_and_search(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    f1 = d / "a.txt"
    f2 = d / "b.txt"
    f1.write_text("Hello world. This file mentions apple and banana.")
    f2.write_text("Another file that mentions CAR and donkey.")

    texts = collect_texts(d)

    assert f1 in texts
    assert f2 in texts
    assert "apple" in texts[f1]

    matches = search_for_text_in_dir("apple", d)
    assert f1 in matches

    matches2 = search_for_text_in_dir("car", d)
    assert f2 in matches2
