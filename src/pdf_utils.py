# src/pdf_utils.py
from pypdf import PdfReader

def pdf_to_text(path: str) -> str:
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        t = page.extract_text()
        if t:
            pages.append(t)
    return "\n".join(pages)
