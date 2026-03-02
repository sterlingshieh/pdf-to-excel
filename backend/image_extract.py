"""Extract text from image files using OCR (pytesseract). Uses AI/heuristic row-column assignment so each set of words gets its own cell."""

from __future__ import annotations

import os
import shutil
from io import BytesIO
from typing import Any, Union

import pytesseract
from PIL import Image

from .layout_extract import grid_from_words_and_image

# Resolve Tesseract so it works when the server is started without it in PATH (e.g. from IDE or run script).
_tesseract_cmd = os.environ.get("TESSERACT_CMD")
if _tesseract_cmd and os.path.isfile(_tesseract_cmd):
    pytesseract.pytesseract.tesseract_cmd = _tesseract_cmd
elif shutil.which("tesseract"):
    pytesseract.pytesseract.tesseract_cmd = shutil.which("tesseract")
elif os.name == "nt":  # Windows: try common install locations
    for _path in (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ):
        if os.path.isfile(_path):
            pytesseract.pytesseract.tesseract_cmd = _path
            break


def extract_image(image_path_or_bytes: Union[str, bytes]) -> list[dict[str, Any]]:
    """
    Extract text from an image via OCR with row/column assignment so each distinct set of words gets its own cell.
    image_path_or_bytes: path to image file, or raw bytes of the image (avoids temp file on Windows).
    Uses AI (OpenAI Vision) when OPENAI_API_KEY is set; otherwise heuristic (y-cluster rows, x-gap columns).
    """
    if isinstance(image_path_or_bytes, bytes):
        image = Image.open(BytesIO(image_path_or_bytes))
    else:
        image = Image.open(image_path_or_bytes)
    grid_cells, merges, table_region = grid_from_words_and_image(image, words=None)
    return [
        {
            "page_number": 1,
            "grid_cells": grid_cells,
            "merges": merges,
            "table_region": table_region,
            "row_bottom_borders": [],
            "text": "",
            "tables": [],
        }
    ]
