from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Iterable

from docx import Document
from pypdf import PdfReader

MAX_FILES = 5
MAX_TOTAL_BYTES = 10 * 1024 * 1024
MAX_TOTAL_CHARACTERS = 60000
SUPPORTED_EXTENSIONS = {"pdf", "docx", "txt", "md"}


def _extract(uploaded_file) -> tuple[str, list[str] | None]:
    suffix = uploaded_file.name.rsplit(".", 1)[-1].lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("Unsupported file format.")
    data = uploaded_file.getvalue()
    if suffix == "pdf":
        reader = PdfReader(BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages), pages
    if suffix == "docx":
        document = Document(BytesIO(data))
        return "\n".join(paragraph.text for paragraph in document.paragraphs), None
    return data.decode("utf-8", errors="replace"), None


def extract_documents(files: Iterable) -> tuple[list[dict], list[str]]:
    files = list(files)
    if len(files) > MAX_FILES:
        return [], ["Process up to 5 files at a time."]
    if sum(len(file.getvalue()) for file in files) > MAX_TOTAL_BYTES:
        return [], ["The combined file size must be 10 MB or less."]
    documents, errors = [], []
    total_characters = 0
    for file in files:
        try:
            text, pages = _extract(file)
            if text.strip():
                if total_characters + len(text) > MAX_TOTAL_CHARACTERS:
                    errors.append(f"{file.name}: exceeds the combined limit of 60,000 characters. Split the document and try again.")
                    continue
                document = {"source": file.name, "text": text}
                if pages is not None:
                    document["pages"] = pages
                documents.append(document)
                total_characters += len(text)
            else:
                errors.append(f"{file.name}: no text found. A scanned PDF may need OCR.")
        except Exception:
            errors.append(f"{file.name}: could not read the file. Check its format, encoding, and password protection.")
    return documents, errors


def load_demo_documents() -> tuple[list[dict], list[str]]:
    demo = Path(__file__).resolve().parents[1] / "demo"
    uploads = []
    for filename in ("study-methods.pdf", "practice-plan.md"):
        upload = BytesIO((demo / filename).read_bytes())
        upload.name = filename
        uploads.append(upload)
    return extract_documents(uploads)
