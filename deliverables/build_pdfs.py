"""Render the project report and model card Markdown to PDF with PyMuPDF."""

from __future__ import annotations

import html
import re
from pathlib import Path

import pymupdf as fitz


ROOT = Path(__file__).parent
CSS = """
body { font-family: sans-serif; font-size: 10.5pt; line-height: 1.42; color: #263646; }
h1 { font-size: 25pt; color: #12304a; margin: 0 0 6pt 0; padding-bottom: 8pt; border-bottom: 2pt solid #198f8a; }
h2 { font-size: 16pt; color: #1c6076; margin-top: 18pt; margin-bottom: 5pt; }
h3 { font-size: 12pt; color: #198f8a; margin-top: 12pt; margin-bottom: 4pt; }
p { margin: 0 0 8pt 0; }
li { margin: 0 0 4pt 0; }
ul, ol { margin-top: 2pt; margin-bottom: 9pt; }
pre { font-family: monospace; font-size: 8.5pt; background-color: #f1f5f7; padding: 8pt; }
code { font-family: monospace; color: #19566e; }
a { color: #146780; text-decoration: underline; }
"""


def inline_markup(value: str) -> str:
    value = html.escape(value, quote=False)
    value = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', value)
    value = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", value)
    tick = chr(96)
    return re.sub(tick + r"([^" + tick + r"]+)" + tick, r"<code>\1</code>", value)


def markdown_to_html(markdown: str) -> str:
    output = ["<html><body>"]
    paragraph: list[str] = []
    list_tag: str | None = None
    code_lines: list[str] = []
    in_code = False

    def flush_paragraph() -> None:
        if paragraph:
            text = " ".join(line.strip() for line in paragraph)
            output.append(f"<p>{inline_markup(text)}</p>")
            paragraph.clear()

    def close_list() -> None:
        nonlocal list_tag
        if list_tag:
            output.append(f"</{list_tag}>")
            list_tag = None

    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_paragraph()
            close_list()
            if in_code:
                output.append(f"<pre>{html.escape(chr(10).join(code_lines))}</pre>")
                code_lines.clear()
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_lines.append(line)
            continue
        if not stripped:
            flush_paragraph()
            close_list()
            continue

        heading = re.match(r"^(#{1,3})\s+(.*)$", stripped)
        if heading:
            flush_paragraph()
            close_list()
            level = len(heading.group(1))
            output.append(f"<h{level}>{inline_markup(heading.group(2))}</h{level}>")
            continue

        unordered = re.match(r"^[-*]\s+(.*)$", stripped)
        ordered = re.match(r"^\d+[.)]\s+(.*)$", stripped)
        if unordered or ordered:
            flush_paragraph()
            desired = "ul" if unordered else "ol"
            if list_tag != desired:
                close_list()
                output.append(f"<{desired}>")
                list_tag = desired
            item = (unordered or ordered).group(1)
            output.append(f"<li>{inline_markup(item)}</li>")
            continue
        paragraph.append(stripped)

    flush_paragraph()
    close_list()
    if in_code:
        output.append(f"<pre>{html.escape(chr(10).join(code_lines))}</pre>")
    output.append("</body></html>")
    return "".join(output)


def render_pdf(markdown_path: Path, pdf_path: Path) -> None:
    story = fitz.Story(
        html=markdown_to_html(markdown_path.read_text(encoding="utf-8")),
        user_css=CSS,
    )
    writer = fitz.DocumentWriter(str(pdf_path))
    page_rect = fitz.Rect(0, 0, 595, 842)
    content_rect = fitz.Rect(48, 48, 547, 794)
    page_count = 0
    while True:
        page_count += 1
        if page_count > 24:
            raise RuntimeError(f"Unexpectedly long document: {markdown_path.name}")
        device = writer.begin_page(page_rect)
        more, _filled = story.place(content_rect)
        story.draw(device)
        writer.end_page()
        if not more:
            break
    writer.close()
    with fitz.open(pdf_path) as pdf:
        if pdf.page_count == 0 or not any(page.get_text().strip() for page in pdf):
            raise RuntimeError(f"Rendered PDF is empty: {pdf_path}")
        print(f"{pdf_path.name}: {pdf.page_count} pages, {pdf_path.stat().st_size:,} bytes")


if __name__ == "__main__":
    render_pdf(ROOT / "Project_Report.md", ROOT / "Project_Report.pdf")
    render_pdf(ROOT / "Model_Card.md", ROOT / "Model_Card.pdf")
