import base64
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

from docx import Document as DocxDocument
from openai import APIConnectionError, APIError, APITimeoutError, OpenAI, RateLimitError
from pypdf import PdfReader

from app.core.config import get_settings


logger = logging.getLogger(__name__)

PDF_VISION_OCR_SYSTEM_PROMPT = (
    "You are an OCR engine for document indexing. Extract every readable word from the PDF page image. "
    "Preserve natural reading order, headings, bullets, labels, dates, numbers, and table structure. "
    "For tables and lab reports, keep one record per line and separate columns with ' | '. "
    "Return plain text only. Do not summarize, interpret, or wrap the answer in markdown."
)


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
    settings = get_settings()
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise ExtractionError("Could not read PDF. The file may be corrupt or encrypted.") from exc

    sections: list[TextSection] = []
    pages_without_text: list[int] = []
    for index, page in enumerate(reader.pages, start=1):
        text = _clean_text(page.extract_text() or "")
        if text and _has_enough_embedded_text(text, settings.pdf_vision_ocr_min_text_chars):
            sections.append(TextSection(text=text, page_number=index))
        else:
            pages_without_text.append(index)

    if pages_without_text:
        sections.extend(_extract_pdf_with_vision_ocr(path, pages_without_text, has_embedded_text=bool(sections)))

    sections.sort(key=lambda section: section.page_number or 0)
    return sections


def _extract_pdf_with_vision_ocr(path: Path, page_numbers: list[int], has_embedded_text: bool) -> list[TextSection]:
    settings = get_settings()
    if not settings.pdf_vision_ocr_enabled:
        return []

    api_key = (settings.openai_api_key or "").strip()
    if not api_key or api_key == "replace-me":
        if has_embedded_text:
            logger.info("Skipping vision OCR for %s because OPENAI_API_KEY is not configured.", path.name)
            return []
        raise ExtractionError(
            "No embedded PDF text was found. Set OPENAI_API_KEY to enable vision OCR for scanned/image PDFs."
        )

    if len(page_numbers) > settings.pdf_vision_ocr_max_pages:
        raise ExtractionError(
            "PDF has "
            f"{len(page_numbers)} image-only pages, but PDF_VISION_OCR_MAX_PAGES is "
            f"{settings.pdf_vision_ocr_max_pages}."
        )

    try:
        import fitz
    except ImportError as exc:
        raise ExtractionError("PyMuPDF is required for scanned/image PDF OCR. Install PyMuPDF.") from exc

    model = (settings.pdf_vision_ocr_model or settings.openai_model).strip()
    client = OpenAI(api_key=api_key)

    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        raise ExtractionError("Could not render PDF pages for vision OCR.") from exc

    try:
        sections: list[TextSection] = []
        for page_number in page_numbers:
            image_b64 = _render_pdf_page_to_png_base64(doc, page_number, settings.pdf_vision_ocr_dpi)
            text = _extract_page_text_with_openai(
                client=client,
                model=model,
                image_b64=image_b64,
                page_number=page_number,
                image_detail=settings.pdf_vision_ocr_image_detail,
                max_output_tokens=settings.pdf_vision_ocr_max_output_tokens,
                request_retries=settings.pdf_vision_ocr_request_retries,
            )
            if text:
                logger.info("Vision OCR extracted %s characters from %s page %s.", len(text), path.name, page_number)
                sections.append(TextSection(text=text, page_number=page_number))
            else:
                logger.warning("Vision OCR returned no text for %s page %s.", path.name, page_number)
        return sections
    finally:
        doc.close()


def _render_pdf_page_to_png_base64(doc: Any, page_number: int, dpi: int) -> str:
    page = doc.load_page(page_number - 1)
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    return base64.b64encode(pix.tobytes("png")).decode("ascii")


def _extract_page_text_with_openai(
    client: OpenAI,
    model: str,
    image_b64: str,
    page_number: int,
    image_detail: str,
    max_output_tokens: int,
    request_retries: int,
) -> str:
    last_exc: Exception | None = None
    for attempt in range(request_retries + 1):
        try:
            response = client.responses.create(
                model=model,
                input=[
                    {"role": "system", "content": PDF_VISION_OCR_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": (
                                    f"Extract all readable text from page {page_number}. "
                                    "Keep headings and each table row on separate lines. "
                                    "For table rows, use this format when possible: "
                                    "test name | status | result | normal range | unit. "
                                    "Return plain text only."
                                ),
                            },
                            {
                                "type": "input_image",
                                "image_url": f"data:image/png;base64,{image_b64}",
                                "detail": image_detail,
                            },
                        ],
                    },
                ],
                max_output_tokens=max_output_tokens,
            )
            return _clean_text(_response_output_text(response))
        except (APIConnectionError, APIError, APITimeoutError, RateLimitError) as exc:
            last_exc = exc
            if attempt >= request_retries:
                break
            time.sleep(1.5 * (attempt + 1))
        except Exception as exc:
            raise ExtractionError(f"Vision OCR failed for page {page_number}: {exc}") from exc

    raise ExtractionError(f"Vision OCR failed for page {page_number}: {last_exc}") from last_exc


def _has_enough_embedded_text(text: str, min_text_chars: int) -> bool:
    if min_text_chars <= 0:
        return bool(text.strip())
    return len("".join(text.split())) >= min_text_chars


def _response_output_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if output_text:
        return str(output_text)

    parts: list[str] = []
    for output_item in getattr(response, "output", []) or []:
        for content_item in getattr(output_item, "content", []) or []:
            text = getattr(content_item, "text", None)
            if text:
                parts.append(str(text))
    return "\n".join(parts)


def _extract_docx(path: Path) -> list[TextSection]:
    try:
        doc = DocxDocument(str(path))
    except Exception as exc:
        sections = _extract_docx_from_xml(path)
        if sections:
            return sections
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


def _extract_docx_from_xml(path: Path) -> list[TextSection]:
    try:
        with ZipFile(path) as archive:
            document_name = _find_docx_document_part(archive)
            if not document_name:
                return []
            xml = archive.read(document_name)
    except (BadZipFile, KeyError, OSError):
        return []

    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError:
        return []

    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    parts: list[str] = []
    for paragraph in root.findall(".//w:p", namespace):
        text = "".join(node.text or "" for node in paragraph.findall(".//w:t", namespace))
        text = _clean_text(text)
        if text:
            parts.append(text)

    text = _clean_text("\n".join(parts))
    return [TextSection(text=text)] if text else []


def _find_docx_document_part(archive: ZipFile) -> str | None:
    for name in archive.namelist():
        if name.replace("\\", "/") == "word/document.xml":
            return name
    return None


def _clean_text(value: str) -> str:
    return "\n".join(line.strip() for line in value.replace("\x00", " ").splitlines() if line.strip())
