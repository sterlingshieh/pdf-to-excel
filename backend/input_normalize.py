"""
Input normalization: PDF -> page images, detect digital vs scanned per page.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Any

import pdfplumber


# Minimum words with non-degenerate bbox to treat a page as digital
DIGITAL_PDF_MIN_WORDS = 15


@dataclass
class PageInput:
    """Normalized input for one page: image bytes and token source."""
    page_number: int  # 1-based
    image_bytes: bytes
    is_digital: bool
    pdfplumber_page: Any  # pdfplumber.page.Page or None


def _is_non_degenerate_word(w: dict) -> bool:
    """True if word has usable bbox (non-zero width and height)."""
    x0, top = w.get("x0", 0), w.get("top", 0)
    x1, bottom = w.get("x1", 0), w.get("bottom", 0)
    return (x1 > x0 and bottom > top) and (x1 - x0) >= 1 and (bottom - top) >= 1


def detect_pdf_page_digital(pdf_bytes: bytes) -> list[bool]:
    """
    Open PDF with pdfplumber and return per-page is_digital.
    Page is digital if extract_words() returns at least DIGITAL_PDF_MIN_WORDS
    and majority have non-degenerate bboxes.
    """
    result: list[bool] = []
    try:
        with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                words = page.extract_words() or []
                non_degen = sum(1 for w in words if _is_non_degenerate_word(w))
                is_digital = len(words) >= DIGITAL_PDF_MIN_WORDS and non_degen >= (len(words) // 2)
                result.append(is_digital)
    except Exception:
        pass
    return result


def get_pdf_page_inputs(
    pdf_bytes: bytes,
    page_images: list[bytes],
) -> list[PageInput]:
    """
    Given PDF bytes and list of page image bytes (from PyMuPDF at 150 DPI),
    return list of PageInput with is_digital and pdfplumber page for each.
    Caller must have rendered pdf to page_images first (e.g. via main._pdf_pages_to_images).
    """
    digital_flags = detect_pdf_page_digital(pdf_bytes)
    # If detection failed or length mismatch, treat all as scanned
    if len(digital_flags) != len(page_images):
        digital_flags = [False] * len(page_images)

    pages_with_plumber: list[Any] = [None] * len(page_images)
    try:
        with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
            for i in range(min(len(pdf.pages), len(page_images))):
                if digital_flags[i]:
                    pages_with_plumber[i] = pdf.pages[i]
    except Exception:
        pages_with_plumber = [None] * len(page_images)
        digital_flags = [False] * len(page_images)

    return [
        PageInput(
            page_number=i + 1,
            image_bytes=img,
            is_digital=digital_flags[i],
            pdfplumber_page=pages_with_plumber[i],
        )
        for i, img in enumerate(page_images)
    ]
