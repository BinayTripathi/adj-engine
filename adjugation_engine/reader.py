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


def read_image_file(path: Path) -> str:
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
    return pytesseract.image_to_string(img)


def extract_text_from_path(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in TEXT_EXTS:
        return read_text_file(path)
    if suffix in PDF_EXTS:
        return read_pdf_file(path)
    if suffix in IMAGE_EXTS:
        return read_image_file(path)
    # Fallback: try reading as text
    try:
        return read_text_file(path)
    except Exception:
        return ""


def find_files(base_dir: Path) -> List[Path]:
    """Recursively find files under base_dir."""
    return [p for p in base_dir.rglob("*") if p.is_file()]


def collect_texts(base_dir: Path, extensions: List[str] = None) -> Dict[Path, str]:
    base_dir = Path(base_dir)
    files = find_files(base_dir)
    out = {}
    for f in files:
        if extensions and f.suffix.lower() not in [e.lower() for e in extensions]:
            continue
        try:
            text = extract_text_from_path(f)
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
