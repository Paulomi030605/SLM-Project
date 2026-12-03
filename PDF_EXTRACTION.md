# PDF text extraction and optional local OCR

## Current pipeline

`app.py` extracts text page by page, attempts table extraction where the installed PyMuPDF supports it, and filters identical lines found in page margins on most pages. It flags low-text pages. With **Run local OCR** enabled, it applies OCR only to pages with fewer than ten selectable words, using the requested Tesseract language and optional tessdata directory. The app reports pages where OCR was used or failed.

OCR runs locally through PyMuPDF's integrated Tesseract support; it does not download an OCR engine or language pack. PyMuPDF's official docs state that OCR needs local Tesseract language data and recommend specifying the tessdata folder rather than relying on automatic discovery. For Windows, a typical folder is `C:/Program Files/Tesseract-OCR/tessdata`; the needed language files must already be present. The default language code is `eng`; multiple languages can be selected with Tesseract codes such as `eng+hin` if both local language packs are installed.

References: [PyMuPDF OCR installation](https://pymupdf.readthedocs.io/en/latest/installation.html), [PyMuPDF OCR language support](https://pymupdf.readthedocs.io/en/latest/ocr/index.html).

## Review requirements

- Compare extracted pages with rendered PDF pages, including multi-column layouts, scanned forms, tables, stamps, and low-resolution pages.
- Manually verify table values and row/column associations. The current OCR path produces text blocks; it does not reliably reconstruct scanned table structure.
- Check repeated headers and footers to ensure the filter removes page furniture without deleting meaningful repeated content.
- Review numbers, dates, negation, units, and acronyms especially carefully after OCR.
- Track OCR-engine and language-pack provenance/version and licence in `data/source_registry.csv` before using OCR text for training or evaluation.
- Report page-level extraction quality and errors on a labelled sample. Do not treat OCR text as ground truth.

The current repository contains no labelled PDF sample, no configured Tesseract language data, and no OCR accuracy measurements. OCR controls are optional and default to off.

## Local check against a long official proceedings PDF

The local 447-page Rajya Sabha proceedings PDF for 10 March 2015 was inspected at PDF pages 134-136 (printed pages 131-133), where Unstarred Question 1332 and its foreign-investment table appear. The pages contain selectable text, but PyMuPDF 1.28.2 `find_tables()` detected no structured tables. Native text extraction recovered the values, while the table headers and cells wrap across lines and the table continues over a page break. Treat this as a concrete table-reconstruction case requiring visual/row-level review; it is not evidence that the app's current table heuristic handles the source correctly. The related user CSV preserves the rows but uses `NA` where the official PDF prints a dash.
