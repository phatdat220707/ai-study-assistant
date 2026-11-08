from __future__ import annotations

from io import BytesIO
from typing import Iterable

from docx import Document
from pypdf import PdfReader


def _extract(uploaded_file) -> str:
    suffix = uploaded_file.name.rsplit(".", 1)[-1].lower()
    data = uploaded_file.getvalue()
    if suffix == "pdf":
        reader = PdfReader(BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == "docx":
        document = Document(BytesIO(data))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)
    return data.decode("utf-8", errors="replace")


def extract_documents(files: Iterable) -> tuple[list[dict], list[str]]:
    documents, errors = [], []
    for file in files:
        try:
            text = _extract(file)
            if text.strip():
                documents.append({"source": file.name, "text": text})
            else:
                errors.append(f"{file.name}: không tìm thấy văn bản (PDF có thể là bản scan).")
        except Exception as exc:
            errors.append(f"{file.name}: {exc}")
    return documents, errors
