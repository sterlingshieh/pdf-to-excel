"""FastAPI app: PDF/image upload -> Excel download."""

import os
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from PIL import Image

import pdfplumber

from .excel_build import build_workbook
from .layout_extract import extract_layout, get_tokens_for_page

ALLOWED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png"}

app = FastAPI(title="PDF to Excel")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_FILE_SIZE_MB = 20
MAX_FILE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@app.get("/health")
def health():
    """Simple check that the server is running."""
    return {"status": "ok"}


@app.get("/")
def index():
    """Serve the upload page."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(index_path, media_type="text/html")


def _pdf_pages_to_images(content: bytes) -> list[bytes]:
    """Render each PDF page to PNG bytes using PyMuPDF."""
    import fitz
    doc = fitz.open(stream=content, filetype="pdf")
    images = []
    try:
        for i in range(len(doc)):
            page = doc[i]
            pix = page.get_pixmap(dpi=150)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 4:
                pil = Image.fromarray(arr, mode="RGBA")
            else:
                pil = Image.fromarray(arr, mode="RGB")
            buf = BytesIO()
            pil.save(buf, format="PNG")
            images.append(buf.getvalue())
    finally:
        doc.close()
    return images


@app.post("/convert")
async def convert(file: UploadFile = File(...)) -> Response:
    """Accept a PDF or image file and return an xlsx workbook. Layout is always preserved (row/column grid from content)."""
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF or image file (e.g. .pdf, .jpg, .png).",
        )
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF or image file (e.g. .pdf, .jpg, .png).",
        )

    content = await file.read()
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size is {MAX_FILE_SIZE_MB} MB.",
        )

    try:
        if ext == ".pdf":
            page_images = _pdf_pages_to_images(content)
            pages_data = []
            # Open PDF once so token extraction (pdfplumber) runs while document is open
            with pdfplumber.open(BytesIO(content)) as pdf:
                for i in range(len(page_images)):
                    pil = Image.open(BytesIO(page_images[i])).convert("RGB")
                    pdf_page = pdf.pages[i] if i < len(pdf.pages) else None
                    # Detect digital: enough words with valid bboxes -> use pdfplumber for tokens
                    is_digital = False
                    if pdf_page is not None:
                        words_raw = pdf_page.extract_words() or []
                        non_degen = sum(
                            1 for w in words_raw
                            if (w.get("x1", 0) > w.get("x0", 0) and w.get("bottom", 0) > w.get("top", 0))
                        )
                        is_digital = len(words_raw) >= 15 and non_degen >= (len(words_raw) // 2)
                    pdf_page_for_tokens = pdf_page if is_digital else None
                    tokens, _ = get_tokens_for_page(pil, i + 1, pdf_page_for_tokens)
                    page_dict = extract_layout(
                        page_images[i],
                        page_number=i + 1,
                        tokens=tokens,
                    )
                    pages_data.append(page_dict)
        else:
            # Single image: use same layout pipeline (OCR tokens, grid, unassigned_tokens, etc.)
            pages_data = [extract_layout(content, page_number=1)]
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read file: {e}",
        )

    if not pages_data:
        raise HTTPException(
            status_code=400,
            detail="File has no extractable content.",
        )

    xlsx_bytes = build_workbook(pages_data)

    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": 'attachment; filename="converted.xlsx"',
        },
    )
