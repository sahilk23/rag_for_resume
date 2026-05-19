from __future__ import annotations

import io


def extract_text_from_txt(data: bytes) -> str:
    # Try UTF-8 first, fallback to latin-1.
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="ignore")


def extract_text_from_pdf(data: bytes) -> str:
    # Prefer pdfplumber, fallback to PyPDF2.
    try:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(data)) as pdf:
            pages = []
            for page in pdf.pages:
                pages.append(page.extract_text() or "")
            return "\n\n".join(pages)
    except Exception:
        pass

    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return "\n\n".join(pages)
    except Exception as e:
        raise ValueError("Failed to extract text from PDF") from e


def extract_text_from_upload(filename: str, data: bytes) -> str:
    name = (filename or "").lower()
    if name.endswith(".pdf"):
        return extract_text_from_pdf(data)
    if name.endswith(".txt"):
        return extract_text_from_txt(data)

    # Best-effort: try as text first, then pdf.
    try:
        return extract_text_from_txt(data)
    except Exception:
        return extract_text_from_pdf(data)
