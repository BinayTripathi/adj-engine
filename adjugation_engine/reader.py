from pathlib import Path
from typing import Dict, List


TEXT_EXTS = {".txt", ".md", ".csv", ".json"}
PDF_EXTS = {".pdf"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


class MissingDependencyError(RuntimeError):
    pass


def read_text_file(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def read_pdf_file(path: Path) -> str:
    try:
        import pdfplumber
    except Exception as e:  # pragma: no cover - dependency check
        raise MissingDependencyError(
            "pdfplumber is required to read PDF files. Install it with `pip install pdfplumber`."
        ) from e

    text_chunks = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            text_chunks.append(page.extract_text() or "")
    return "\n".join(text_chunks)


def read_image_file(path: Path, ocr_langs: List[str] | None = None) -> str:
    try:
        from PIL import Image
    except Exception as e:  # pragma: no cover - dependency check
        raise MissingDependencyError(
            "Pillow is required to open image files. Install it with `pip install pillow`."
        ) from e

    try:
        import pytesseract
    except Exception as e:  # pragma: no cover - dependency check
        raise MissingDependencyError(
            "pytesseract is required for OCR. Install it with `pip install pytesseract` and make sure the Tesseract engine is installed."
        ) from e

    img = Image.open(path)

    # Compose tesseract lang string (e.g., 'eng+hin+tam')
    if ocr_langs:
        lang_str = "+".join([l.strip() for l in ocr_langs if l and l.strip()])
    else:
        lang_str = "eng"

    try:
        return pytesseract.image_to_string(img, lang=lang_str)
    except Exception as e:
        # Surface helpful message if language data missing or tesseract not configured
        raise MissingDependencyError(
            f"OCR failed for languages '{lang_str}': {e}. Ensure Tesseract is installed and the requested language data is present (tessdata)."
        ) from e


def extract_text_from_path(path: Path, ocr_langs: List[str] | None = None) -> str:
    suffix = path.suffix.lower()
    if suffix in TEXT_EXTS:
        return read_text_file(path)
    if suffix in PDF_EXTS:
        return read_pdf_file(path)
    if suffix in IMAGE_EXTS:
        return read_image_file(path, ocr_langs=ocr_langs)
    # Fallback: try reading as text
    try:
        return read_text_file(path)
    except Exception:
        return ""


def find_files(base_dir: Path) -> List[Path]:
    """Recursively find files under base_dir."""
    return [p for p in base_dir.rglob("*") if p.is_file()]


def collect_texts(base_dir: Path, extensions: List[str] = None) -> Dict[Path, str]:
    import os

    base_dir = Path(base_dir)
    files = find_files(base_dir)
    out = {}

    # Read OCR languages from environment variable (comma-separated), if present
    ocr_env = os.getenv("OCR_LANGS")
    if ocr_env:
        ocr_langs = [p.strip() for p in ocr_env.split(",") if p.strip()]
    else:
        ocr_langs = None

    for f in files:
        if extensions and f.suffix.lower() not in [e.lower() for e in extensions]:
            continue
        try:
            text = extract_text_from_path(f, ocr_langs=ocr_langs)
            if text and text.strip():
                out[f] = text
        except MissingDependencyError:
            # Re-raise to help user install deps
            raise
        except Exception:
            # Ignore unreadable files
            continue
    return out


def search_for_text_in_dir(query: str, base_dir: Path) -> List[Path]:
    """Return list of file paths where the query string is found (case-insensitive)."""
    base_dir = Path(base_dir)
    matches = []
    texts = collect_texts(base_dir)
    q = query.lower()
    for p, txt in texts.items():
        if q in txt.lower():
            matches.append(p)
    return matches
