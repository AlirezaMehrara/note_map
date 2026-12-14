"""Turning a file into clean text."""
import re
import unicodedata
from pathlib import Path

SUFFIXES = {".txt", ".md", ".rst", ".csv", ".pdf", ".docx"}
PERSIAN = str.maketrans({"ي": "ی", "ك": "ک", "\u00ad": None, "\x00": None})


def clean(text: str) -> str:
    # NFKC also repairs the Arabic "presentation forms" that PDFs often contain.
    text = unicodedata.normalize("NFKC", text).translate(PERSIAN)
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", text)).strip()


def read_docx(path: str) -> str:
    import docx
    from docx.table import Table

    blocks = []
    for item in docx.Document(path).iter_inner_content():  # keeps tables in place
        if isinstance(item, Table):
            blocks.append("\n".join(" | ".join(c.text for c in row.cells) for row in item.rows))
        elif item.text.strip():
            heading = item.style.name.startswith("Heading")
            blocks.append(f"# {item.text}" if heading else item.text)
    return "\n\n".join(blocks)


def extract(path: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        return clean("\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages))
    if suffix == ".docx":
        return clean(read_docx(path))
    data = Path(path).read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return clean(data.decode("utf-16"))
    try:
        return clean(data.decode("utf-8-sig"))
    except UnicodeDecodeError:
        return clean(data.decode("cp1256"))  # older Persian/Arabic Windows files
