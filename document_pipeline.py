"""Local PDF extraction and page-aware chunking for the assistant."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from pathlib import Path
from typing import BinaryIO

import pymupdf as fitz


def _normalise_page_line(line: str) -> str:
    """Normalise only for repeated-header/footer matching."""
    return re.sub(r"\s+", " ", line).strip().casefold()


def _table_text(table) -> str:
    rows = []
    for row in table.extract() or []:
        values = [re.sub(r"\s+", " ", str(value or "")).strip() for value in row]
        if any(values):
            rows.append(" | ".join(values))
    return "\n".join(rows)


def _block_text(blocks) -> str:
    return "\n".join(
        str(block[4]).strip()
        for block in blocks
        if len(block) > 4 and str(block[4]).strip()
    )


def _read_pdf_bytes(source: bytes | bytearray | BinaryIO) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    source.seek(0)
    return source.read()


def extract_pages(
    source: bytes | bytearray | BinaryIO,
    *,
    ocr_enabled: bool = False,
    ocr_language: str = "eng",
    tessdata: str | None = None,
) -> list[dict]:
    """Extract selectable PDF text with one-based PDF page numbers.

    This keeps the existing PyMuPDF block/table/OCR approach. OCR is local and
    runs only on pages with fewer than ten native words.
    """
    pdf_bytes = _read_pdf_bytes(source)
    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    page_records = []
    furniture_occurrences: dict[str, set[int]] = {}
    try:
        for number, page in enumerate(pdf, start=1):
            page_height = page.rect.height or 1
            blocks = page.get_text("blocks", sort=True)
            native_text = _block_text(blocks)
            ocr_used = False
            ocr_error = None

            if ocr_enabled and len(re.findall(r"\w+", native_text)) < 10:
                try:
                    ocr_page = page.get_textpage_ocr(
                        language=ocr_language,
                        dpi=300,
                        full=True,
                        tessdata=tessdata or None,
                    )
                    ocr_blocks = page.get_text("blocks", textpage=ocr_page, sort=True)
                    ocr_text = _block_text(ocr_blocks)
                    if len(re.findall(r"\w+", ocr_text)) > len(re.findall(r"\w+", native_text)):
                        blocks = ocr_blocks
                        ocr_used = True
                except Exception:
                    ocr_error = (
                        "Local OCR failed; check PyMuPDF OCR support, Tesseract, "
                        "tessdata, and the selected language."
                    )

            replacements = []
            find_tables = getattr(page, "find_tables", None)
            if callable(find_tables):
                try:
                    for table in find_tables().tables:
                        rendered = _table_text(table)
                        if rendered:
                            replacements.append((fitz.Rect(table.bbox), rendered))
                except Exception:
                    # Ordinary text remains available when table detection fails.
                    replacements = []

            kept_blocks = []
            for block in blocks:
                x0, y0, x1, y1, text = block[:5]
                if len(block) > 6 and block[6] != 0:
                    continue
                rect = fitz.Rect(x0, y0, x1, y1)
                if any(rect.intersects(table_rect) for table_rect, _ in replacements):
                    continue
                text = str(text).strip()
                if text:
                    kept_blocks.append({"rect": rect, "text": text})

            for table_rect, rendered in replacements:
                kept_blocks.append({"rect": table_rect, "text": rendered})
            kept_blocks.sort(key=lambda item: (round(item["rect"].y0, 1), item["rect"].x0))

            lines = []
            for block in kept_blocks:
                for line in block["text"].splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    lines.append({"text": line, "y": block["rect"].y0})
                    if block["rect"].y0 <= page_height * 0.10 or block["rect"].y1 >= page_height * 0.90:
                        key = _normalise_page_line(line)
                        if len(key) > 2:
                            furniture_occurrences.setdefault(key, set()).add(number)

            page_records.append({
                "page": number,
                "lines": lines,
                "ocr_used": ocr_used,
                "ocr_error": ocr_error,
            })
    finally:
        pdf.close()

    min_pages = max(2, math.ceil(len(page_records) * 0.6))
    repeated_furniture = {
        line for line, page_numbers in furniture_occurrences.items()
        if len(page_numbers) >= min_pages
    }

    pages = []
    for record in page_records:
        retained = [
            line["text"] for line in record["lines"]
            if _normalise_page_line(line["text"]) not in repeated_furniture
        ]
        text = "\n".join(retained).strip()
        pages.append({
            "page": record["page"],
            "text": text,
            "scanned": len(re.findall(r"\w+", text)) < 10,
            "ocr_used": record["ocr_used"],
            "ocr_error": record["ocr_error"],
        })
    return pages


def document_id(pdf_bytes: bytes) -> str:
    """Return a stable content hash for idempotent document ingestion."""
    return hashlib.sha256(pdf_bytes).hexdigest()


def _clean_for_chunking(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch if ch in "\n\t" or ord(ch) >= 32 else " " for ch in text)
    return "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()).strip()


def _split_long_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = max(text.rfind("\n", start + chunk_size // 2, end),
                           text.rfind(" ", start + chunk_size // 2, end))
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
        while start < len(text) and text[start].isspace():
            start += 1
    return chunks


def chunk_pages(
    pages: list[dict],
    document_name: str,
    doc_id: str,
    *,
    chunk_size: int = 1200,
    overlap: int = 180,
) -> list[dict]:
    """Split page text into overlapping chunks without losing page citations."""
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    chunks = []
    global_index = 0
    for page in pages:
        text = _clean_for_chunking(page.get("text", ""))
        if not text:
            continue
        for piece in _split_long_text(text, chunk_size, overlap):
            chunks.append({
                "id": f"{doc_id}:{global_index}",
                "document_id": doc_id,
                "document_name": Path(document_name).name,
                "page": int(page["page"]),
                "chunk_index": global_index,
                "text": piece,
            })
            global_index += 1
    return chunks
