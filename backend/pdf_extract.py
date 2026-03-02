"""Extract text and tables from PDF pages using pdfplumber."""

from __future__ import annotations

from typing import Any

import pdfplumber


def extract_pdf(pdf_path: str) -> list[dict[str, Any]]:
    """
    Extract text and tables from each page of a PDF.

    Returns a list of page dicts with:
      - page_number: 1-based index
      - text: full page text
      - tables: list of 2D arrays (rows of cells)
    """
    pages_data: list[dict[str, Any]] = []

    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            page_number = i + 1
            text = page.extract_text() or ""

            tables = []
            found_tables = page.find_tables()
            if found_tables:
                for table in found_tables:
                    rows = table.extract()
                    if rows:
                        tables.append(rows)

            pages_data.append({
                "page_number": page_number,
                "text": text.strip(),
                "tables": tables,
            })

    return pages_data
