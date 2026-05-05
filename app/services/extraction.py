from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader


@dataclass(frozen=True)
class TextSection:
    text: str
    page_number: int | None = None


class ExtractionError(Exception):
    pass


def extract_text(path: Path) -> list[TextSection]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _extract_pdf(path)
    if suffix == ".docx":
        return _extract_docx(path)
    raise ExtractionError(f"Unsupported document type: {suffix}")


def _extract_pdf(path: Path) -> list[TextSection]:
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise ExtractionError("Could not read PDF. The file may be corrupt or encrypted.") from exc

    sections: list[TextSection] = []
    for index, page in enumerate(reader.pages, start=1):
        text = _clean_text(page.extract_text() or "")
        if text:
            sections.append(TextSection(text=text, page_number=index))
    return sections


def _extract_docx(path: Path) -> list[TextSection]:
    try:
        doc = DocxDocument(str(path))
    except Exception as exc:
        raise ExtractionError("Could not read DOCX. The file may be corrupt.") from exc

    parts: list[str] = []
    parts.extend(paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip())
    for table in doc.tables:
        for row in table.rows:
            cells = [_clean_text(cell.text) for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    text = _clean_text("\n".join(parts))
    return [TextSection(text=text)] if text else []


def _clean_text(value: str) -> str:
    return "\n".join(line.strip() for line in value.replace("\x00", " ").splitlines() if line.strip())
