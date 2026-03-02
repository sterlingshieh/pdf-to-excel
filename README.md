# pdf-to-excel

Web app that converts PDFs and images to Excel workbooks. Upload a PDF or image (e.g. JPG, PNG) and download an `.xlsx` file with one sheet per page (or one sheet per image); tables are extracted into cells and remaining text is placed in rows. Images are processed with OCR.

## Setup

```bash
pip install -r requirements.txt
```

For **image** conversion (JPG, PNG), [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) must be installed. On Windows, install from [UB-Mannheim/tesseract](https://github.com/UB-Mannheim/tesseract/wiki). The app looks for Tesseract in your PATH, or in `C:\Program Files\Tesseract-OCR\` on Windows. If you installed it elsewhere, set the environment variable `TESSERACT_CMD` to the full path to `tesseract.exe` (e.g. `C:\MyApps\Tesseract\tesseract.exe`).

**Preserve layout (forms/tables)** — Check “Preserve layout (forms/tables)” when uploading to run layout-aware extraction: the app detects grid lines (OpenCV) or infers structure when no lines are drawn (optional OpenAI Vision). The Excel output mirrors the form/table layout. For this mode, **OpenAI Vision** is used only when drawn lines are not detected; set the **`OPENAI_API_KEY`** environment variable to your OpenAI API key if you want that fallback. Never commit or hardcode the key; the app reads it only from the environment.

## Run

**Option A – run scripts (easiest)**  
Double‑click `run.bat` or in PowerShell run `.\run.ps1` from the project folder. Keep the window open, then open **http://127.0.0.1:8000** in your browser.

**Option B – command line**  
From the project root:

```bash
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

**If the page doesn’t load**

1. Confirm the server is running (the terminal should show “Application startup complete” and no errors).
2. Try the health check first: open **http://127.0.0.1:8000/health** — you should see `{"status":"ok"}`. If that works but the main page doesn’t, the issue is with the main page or browser.
3. Try **http://localhost:8000** instead of 127.0.0.1.
4. If port 8000 might be in use or blocked, run `.\run-port-8080.ps1` and open **http://127.0.0.1:8080**.
5. Temporarily allow Python through Windows Firewall or try with firewall/antivirus disabled to see if they block localhost.

## Modes

- **Default** — PDFs are parsed with pdfplumber (text + tables); images are OCR’d and written as text. One sheet per page.
- **Preserve layout** — Enable via the checkbox on the upload page. Uses OpenCV to detect grid lines; if none are found, can use OpenAI Vision (when `OPENAI_API_KEY` is set) to infer where grid lines would go. OCR text is assigned to cells and the Excel sheet reflects the form/table structure.

## Limits

- Maximum file size: 20 MB.
- Accepted formats: PDF (`.pdf`), images (`.jpg`, `.jpeg`, `.png`).
