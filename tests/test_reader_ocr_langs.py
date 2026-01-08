from pathlib import Path
import importlib

from adjugation_engine.reader import read_image_file


class FakeImage:
    pass


def test_read_image_file_passes_langs(monkeypatch, tmp_path):
    p = tmp_path / "img.png"
    p.write_text("fake")

    called = {}

    class FakeImageLib:
        @staticmethod
        def open(path):
            return FakeImage()

    class FakeTesseract:
        @staticmethod
        def image_to_string(img, lang=None):
            called['lang'] = lang
            return 'detected text'

    monkeypatch.setitem(importlib.import_module('sys').modules, 'PIL', importlib.import_module('builtins'))
    monkeypatch.setattr('adjugation_engine.reader.Image', FakeImageLib.open)
    monkeypatch.setattr('adjugation_engine.reader.pytesseract', FakeTesseract)

    # Call with explicit languages
    out = read_image_file(p, ocr_langs=['eng', 'hin'])
    assert out == 'detected text'
    assert called['lang'] == 'eng+hin'

    # Call with no languages -> default 'eng'
    called.clear()
    out2 = read_image_file(p, ocr_langs=None)
    assert out2 == 'detected text'
    assert called['lang'] == 'eng'