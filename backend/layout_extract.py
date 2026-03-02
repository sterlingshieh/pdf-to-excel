"""
Layout-aware extraction: preprocess, detect or infer grid lines, OCR, assign words to cells, detect merges.
Uses OpenCV for drawn lines; OpenAI Vision (OPENAI_API_KEY from env only) when lines are absent.
"""

from __future__ import annotations

import base64
import json
import os
import re
from io import BytesIO
from typing import Any

import cv2
import numpy as np
import pytesseract
from PIL import Image

# Tesseract: reuse resolution from image_extract if already set
def _ensure_tesseract():
    import shutil
    _cmd = getattr(pytesseract.pytesseract, "tesseract_cmd", None)
    if _cmd and os.path.isfile(_cmd):
        _dir = os.path.dirname(_cmd)
        _path = os.environ.get("PATH", "")
        if _path.split(os.pathsep)[0] != _dir:
            os.environ["PATH"] = _dir + os.pathsep + _path
        return
    _cmd = os.environ.get("TESSERACT_CMD")
    if _cmd and os.path.isfile(_cmd):
        pytesseract.pytesseract.tesseract_cmd = _cmd
    elif shutil.which("tesseract"):
        pytesseract.pytesseract.tesseract_cmd = shutil.which("tesseract")
    elif os.name == "nt":
        for _p in (r"C:\Program Files\Tesseract-OCR\tesseract.exe", r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"):
            if os.path.isfile(_p):
                pytesseract.pytesseract.tesseract_cmd = _p
                break
    _cmd = getattr(pytesseract.pytesseract, "tesseract_cmd", None)
    if _cmd and os.path.isfile(_cmd):
        _dir = os.path.dirname(_cmd)
        if os.environ.get("PATH", "").split(os.pathsep)[0] != _dir:
            os.environ["PATH"] = _dir + os.pathsep + os.environ.get("PATH", "")


# --- Preprocess ---
def _to_numpy(pil_image: Image.Image) -> np.ndarray:
    return np.array(pil_image)


def _to_pil(arr: np.ndarray) -> Image.Image:
    if arr.ndim == 2:
        return Image.fromarray(arr)
    return Image.fromarray(arr[:, :, ::-1] if arr.shape[2] == 3 else arr)


def _deskew(gray: np.ndarray) -> np.ndarray:
    coords = np.column_stack(np.where(gray < 128))
    if coords.size < 100:
        return gray
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    elif angle > 45:
        angle = angle - 90
    if abs(angle) < 0.5:
        return gray
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _contrast(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def preprocess(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    gray = _deskew(gray)
    gray = _contrast(gray)
    return gray


# --- Line detection ---
MIN_LINE_COUNT = 4  # minimum horizontal + vertical lines to consider a grid
ANGLE_TOL = np.pi / 18  # ~10 deg


def _get_lines(gray: np.ndarray) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80, minLineLength=min(gray.shape) // 20, maxLineGap=20)
    if lines is None:
        return [], []
    h_lines, v_lines = [], []
    for line in lines.reshape(-1, 4):
        x1, y1, x2, y2 = line
        dx, dy = x2 - x1, y2 - y1
        length = np.hypot(dx, dy)
        if length < 1:
            continue
        angle = np.arctan2(abs(dy), abs(dx))
        if angle < ANGLE_TOL or angle > (np.pi / 2 - ANGLE_TOL):
            h_lines.append((float(x1), float(y1), float(x2), float(y2)))
        elif np.pi / 2 - ANGLE_TOL <= angle <= np.pi / 2 + ANGLE_TOL:
            v_lines.append((float(x1), float(y1), float(x2), float(y2)))
    return h_lines, v_lines


def _merge_nearby(lines: list[tuple[float, float, float, float]], is_horizontal: bool, gap: float) -> list[tuple[float, float, float, float]]:
    if not lines:
        return []
    # sort by position (y for horizontal, x for vertical)
    key_idx = 1 if is_horizontal else 0
    sorted_lines = sorted(lines, key=lambda L: (L[key_idx] + L[key_idx + 2]) / 2)
    merged = [sorted_lines[0]]
    for L in sorted_lines[1:]:
        pos = (L[key_idx] + L[key_idx + 2]) / 2
        last_pos = (merged[-1][key_idx] + merged[-1][key_idx + 2]) / 2
        if abs(pos - last_pos) <= gap:
            continue
        merged.append(L)
    return merged


def _line_to_coord(line: tuple[float, float, float, float], is_horizontal: bool) -> float:
    return (line[1] + line[3]) / 2 if is_horizontal else (line[0] + line[2]) / 2


def _intersections_to_cells(h_lines: list, v_lines: list, img_h: int, img_w: int) -> list[list[tuple[int, int, int, int]]]:
    """Return grid_cells as 2D list of bbox (x1,y1,x2,y2) per cell. Empty if not enough structure."""
    if len(h_lines) < 2 or len(v_lines) < 2:
        return []
    h_pos = sorted([_line_to_coord(L, True) for L in h_lines])
    v_pos = sorted([_line_to_coord(L, False) for L in v_lines])
    # extend to image bounds
    h_pos = [0.0] + h_pos + [float(img_h)]
    v_pos = [0.0] + v_pos + [float(img_w)]
    cells = []
    for i in range(len(h_pos) - 1):
        row = []
        for j in range(len(v_pos) - 1):
            x1, x2 = int(v_pos[j]), int(v_pos[j + 1])
            y1, y2 = int(h_pos[i]), int(h_pos[i + 1])
            if x2 > x1 and y2 > y1:
                row.append((x1, y1, x2, y2))
            else:
                row.append((x1, y1, x1 + 1, y1 + 1))
        if row:
            cells.append(row)
    return cells


def _compute_grid_confidence(
    cells: list[list[tuple[int, int, int, int]]],
    num_h_lines: int,
    num_v_lines: int,
) -> float:
    """Return confidence in [0.0, 1.0]. 0 if no grid; else based on line count."""
    if not cells or len(cells) <= 1:
        return 0.0
    total_lines = num_h_lines + num_v_lines
    return min(1.0, total_lines / 20.0)


def _draw_debug_grid_image(
    image_rgb: np.ndarray,
    h_lines: list[tuple[float, float, float, float]],
    v_lines: list[tuple[float, float, float, float]],
    cells: list[list[tuple[int, int, int, int]]],
) -> bytes:
    """Draw lines and cell rectangles on a copy of the image; return PNG bytes."""
    vis = image_rgb.copy() if image_rgb.ndim == 3 else cv2.cvtColor(image_rgb, cv2.COLOR_GRAY2BGR)
    for (x1, y1, x2, y2) in h_lines:
        cv2.line(vis, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
    for (x1, y1, x2, y2) in v_lines:
        cv2.line(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
    for row in cells:
        for (cx1, cy1, cx2, cy2) in row:
            cv2.rectangle(vis, (int(cx1), int(cy1)), (int(cx2), int(cy2)), (0, 255, 0), 1)
    buf = BytesIO()
    Image.fromarray(vis).save(buf, format="PNG")
    return buf.getvalue()


# --- OpenAI Vision fallback (disabled: use heuristic/position-based grid only) ---
def _infer_grid_vision(image: np.ndarray, pil_image: Image.Image) -> list[list[tuple[int, int, int, int]]] | None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
    except Exception:
        return None
    # Encode image as base64
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    buf = BytesIO()
    pil_image.save(buf, format="PNG")
    b64 = base64.standard_b64encode(buf.getvalue()).decode("ascii")
    prompt = (
        "This image is a form or table. Reply with a JSON object containing two arrays: "
        '"horizontal_lines" (list of y-coordinates for horizontal divider lines, top to bottom) and '
        '"vertical_lines" (list of x-coordinates for vertical divider lines, left to right). '
        "Include the implied grid lines even if they are not drawn. Return only valid JSON, no other text."
    )
    try:
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ]},
            ],
            max_tokens=1024,
        )
        text = resp.choices[0].message.content or ""
    except Exception:
        return None
    # Parse JSON (handle markdown code block)
    text = text.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        text = m.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    h_pos = data.get("horizontal_lines") or data.get("horizontal") or []
    v_pos = data.get("vertical_lines") or data.get("vertical") or []
    if len(h_pos) < 2 or len(v_pos) < 2:
        return None
    h_pos = sorted([float(p) for p in h_pos])
    v_pos = sorted([float(p) for p in v_pos])
    img_h, img_w = image.shape[:2]
    h_pos = [0.0] + h_pos + [float(img_h)]
    v_pos = [0.0] + v_pos + [float(img_w)]
    cells = []
    for i in range(len(h_pos) - 1):
        row = []
        for j in range(len(v_pos) - 1):
            x1, x2 = int(v_pos[j]), int(v_pos[j + 1])
            y1, y2 = int(h_pos[i]), int(h_pos[i + 1])
            if x2 > x1 and y2 > y1:
                row.append((x1, y1, x2, y2))
            else:
                row.append((x1, y1, x1 + 1, y1 + 1))
        if row:
            cells.append(row)
    return cells if cells else None


# --- Position-based grid (proportional layout: row/col from y/x on page) ---
GRID_ROWS_PER_PX = 30  # one logical row per this many px vertically (tunable)
GRID_COLS_PER_PX = 40  # one logical column per this many px horizontally (tunable)
GRID_MIN_ROWS = 40
GRID_MIN_COLS = 20


def _group_words_into_cells(
    words: list[tuple[str, int, int, int, int]],
) -> list[tuple[str, int, int, int, int]]:
    """Group words by y (rows) then by x (columns); return list of (text, x1, y1, x2, y2) per cell, bbox = union of word bboxes."""
    if not words:
        return []
    heights = [wy2 - wy1 for _, _, wy1, _, wy2 in words]
    median_h = float(np.median(heights)) if heights else 15.0
    row_threshold = max(median_h * 0.6, 5.0)
    by_y: list[list[tuple[str, int, int, int, int]]] = []
    sorted_words = sorted(words, key=lambda w: (w[2] + w[4]) / 2)
    current_row: list[tuple[str, int, int, int, int]] = [sorted_words[0]]
    current_y = (sorted_words[0][2] + sorted_words[0][4]) / 2
    for w in sorted_words[1:]:
        cy = (w[2] + w[4]) / 2
        if abs(cy - current_y) <= row_threshold:
            current_row.append(w)
        else:
            by_y.append(current_row)
            current_y = cy
            current_row = [w]
    if current_row:
        by_y.append(current_row)
    # Within each row, cluster by x
    result: list[tuple[str, int, int, int, int]] = []
    for row_words in by_y:
        row_words_sorted = sorted(row_words, key=lambda w: (w[1] + w[3]) / 2)
        widths = [w[3] - w[1] for w in row_words_sorted]
        median_w = float(np.median(widths)) if widths else 20.0
        col_gap_threshold = max(median_w * 1.2, 15.0)
        current_cell: list[tuple[str, int, int, int, int]] = [row_words_sorted[0]]
        x1_min, y1_min = row_words_sorted[0][1], row_words_sorted[0][2]
        x2_max, y2_max = row_words_sorted[0][3], row_words_sorted[0][4]
        for w in row_words_sorted[1:]:
            text, wx1, wy1, wx2, wy2 = w
            gap = wx1 - x2_max
            if gap >= col_gap_threshold:
                text_str = " ".join(t[0] for t in current_cell).strip()
                result.append((text_str, x1_min, y1_min, x2_max, y2_max))
                current_cell = [w]
                x1_min, y1_min, x2_max, y2_max = wx1, wy1, wx2, wy2
            else:
                current_cell.append(w)
                x1_min = min(x1_min, wx1)
                y1_min = min(y1_min, wy1)
                x2_max = max(x2_max, wx2)
                y2_max = max(y2_max, wy2)
        text_str = " ".join(t[0] for t in current_cell).strip()
        result.append((text_str, x1_min, y1_min, x2_max, y2_max))
    return result


def _snap_to_nearest(value: float, sorted_list: list[float]) -> int:
    """Return index of the element in sorted_list closest to value."""
    if not sorted_list:
        return 0
    best_i = 0
    best_dist = abs(value - sorted_list[0])
    for i, v in enumerate(sorted_list):
        d = abs(value - v)
        if d < best_dist:
            best_dist = d
            best_i = i
    return best_i


def _compute_row_baselines(
    groups: list[tuple[str, int, int, int, int]],
    merge_threshold_y: float,
) -> list[float]:
    """From groups (text, x1, y1, x2, y2), collect y_center, sort, merge within threshold; return sorted baselines."""
    if not groups:
        return []
    y_centers = [(g[2] + g[4]) / 2 for g in groups]
    y_centers = sorted(set(y_centers))
    baselines: list[float] = [y_centers[0]]
    for y in y_centers[1:]:
        if y - baselines[-1] <= merge_threshold_y:
            continue
        baselines.append(y)
    return baselines


def _compute_column_boundaries(
    groups: list[tuple[str, int, int, int, int]],
    merge_threshold_x: float,
) -> list[float]:
    """From groups (text, x1, y1, x2, y2), collect x1 (left edge), sort, merge within threshold; return sorted column x."""
    if not groups:
        return []
    x1s = [g[1] for g in groups]
    x1s = sorted(set(x1s))
    boundaries: list[float] = [x1s[0]]
    for x in x1s[1:]:
        if x - boundaries[-1] <= merge_threshold_x:
            continue
        boundaries.append(x)
    return boundaries


def _refine_groups_with_column_boundaries(
    groups: list[tuple[str, int, int, int, int]],
    col_boundaries: list[float],
    words: list[tuple[str, int, int, int, int]],
) -> list[tuple[str, int, int, int, int]]:
    """
    For groups that look like concatenated header text and span multiple columns, split them into
    separate groups by reassigning underlying words to the nearest column based on col_boundaries.
    """
    if not groups or not col_boundaries or len(col_boundaries) < 2 or not words:
        return groups

    refined: list[tuple[str, int, int, int, int]] = []
    for text, gx1, gy1, gx2, gy2 in groups:
        if not _is_concatenated_header_cell(text):
            refined.append((text, gx1, gy1, gx2, gy2))
            continue

        # Collect words whose centers fall inside this group's bbox
        words_in_group: list[tuple[str, int, int, int, int]] = []
        for w_text, wx1, wy1, wx2, wy2 in words:
            cx = (wx1 + wx2) / 2
            cy = (wy1 + wy2) / 2
            if gx1 <= cx <= gx2 and gy1 <= cy <= gy2:
                words_in_group.append((w_text, wx1, wy1, wx2, wy2))

        if not words_in_group:
            refined.append((text, gx1, gy1, gx2, gy2))
            continue

        # Bucket words by nearest column boundary
        col_to_words: dict[int, list[tuple[str, int, int, int, int]]] = {}
        for w_text, wx1, wy1, wx2, wy2 in words_in_group:
            cx = (wx1 + wx2) / 2
            c_idx = _snap_to_nearest(float(cx), col_boundaries)
            col_to_words.setdefault(c_idx, []).append((w_text, wx1, wy1, wx2, wy2))

        if len(col_to_words) <= 1:
            refined.append((text, gx1, gy1, gx2, gy2))
            continue

        # Build one group per occupied column, ordered left-to-right by column index
        for c_idx in sorted(col_to_words.keys()):
            col_words = sorted(col_to_words[c_idx], key=lambda w: (w[1] + w[3]) / 2)
            if not col_words:
                continue
            texts = [w[0] for w in col_words]
            nx1 = min(w[1] for w in col_words)
            ny1 = min(w[2] for w in col_words)
            nx2 = max(w[3] for w in col_words)
            ny2 = max(w[4] for w in col_words)
            refined.append((" ".join(texts).strip(), nx1, ny1, nx2, ny2))

    return refined


def _has_answer_line_to_right(
    x2: float,
    y_center: float,
    line_height: float,
    h_lines: list[tuple[float, float, float, float]],
    page_width: float,
) -> bool:
    """True if there is a horizontal line segment to the right of x2 on the same horizontal band (y near y_center)."""
    y_tol = max(line_height * 0.5, 8.0)
    for (lx1, ly1, lx2, ly2) in h_lines:
        ly = (ly1 + ly2) / 2
        if abs(ly - y_center) > y_tol:
            continue
        lx_min, lx_max = min(lx1, lx2), max(lx1, lx2)
        if lx_max >= x2 and lx_min <= page_width and (lx_max - lx_min) > page_width * 0.05:
            return True
    return False


def _position_based_grid_from_words(
    words: list[tuple[str, int, int, int, int]],
    page_width: float,
    page_height: float,
    h_lines: list[tuple[float, float, float, float]] | None = None,
) -> tuple[list[list[str]], list[tuple[int, int, int, int]]]:
    """
    Build a position-based grid using data-driven row baselines and column boundaries.
    Row = snap y_center to nearest baseline; column = snap x1 (left edge) to nearest boundary.
    On collision, nudge to next empty column instead of concatenating.
    """
    if not words:
        return [], []
    page_width = max(page_width, 1.0)
    page_height = max(page_height, 1.0)
    groups = _group_words_into_cells(words)
    if not groups:
        return [], []

    heights = [g[4] - g[2] for g in groups]
    widths = [g[3] - g[1] for g in groups]
    median_h = float(np.median(heights)) if heights else 15.0
    median_w = float(np.median(widths)) if widths else 20.0
    merge_threshold_y = max(median_h * 0.6, 5.0)
    merge_threshold_x = max(median_w * 0.5, 10.0)

    baselines = _compute_row_baselines(groups, merge_threshold_y)
    col_boundaries = _compute_column_boundaries(groups, merge_threshold_x)

    # Refine header-like groups whose text looks like multiple concatenated column headers
    # by reassigning their underlying words to columns based on col_boundaries.
    groups = _refine_groups_with_column_boundaries(groups, col_boundaries, words)

    num_rows = max(1, len(baselines))
    num_cols = max(1, len(col_boundaries))
    grid: list[list[str]] = [["" for _ in range(num_cols)] for _ in range(num_rows)]
    reserved: set[tuple[int, int]] = set()
    line_height = page_height / num_rows if num_rows else 15.0

    for text, x1, y1, x2, y2 in groups:
        y_center = (y1 + y2) / 2
        r = _snap_to_nearest(y_center, baselines)
        c = _snap_to_nearest(float(x1), col_boundaries)
        r = max(0, min(r, num_rows - 1))
        c = max(0, min(c, num_cols - 1))
        while c < num_cols and (grid[r][c].strip() or (r, c) in reserved):
            c += 1
        if c >= num_cols:
            continue
        has_answer = False
        if h_lines:
            has_answer = _has_answer_line_to_right(float(x2), y_center, line_height, h_lines, page_width)
        grid[r][c] = text
        if has_answer and c + 1 < num_cols:
            reserved.add((r, c + 1))
            grid[r][c + 1] = ""

    return grid, []


# --- AI-based and heuristic row/column assignment (distinct word sets -> own row/column) ---
def _heuristic_grid_from_words(
    words: list[tuple[str, int, int, int, int]],
) -> tuple[list[list[str]], list[tuple[int, int, int, int]]]:
    """
    Cluster words by y for rows, then by x (gaps) within each row for columns.
    Returns (grid_cells 2D, merges list). Same row = similar y; same row different col = significant x gap.
    """
    if not words:
        return [], []
    # Use vertical center for row clustering
    heights = [wy2 - wy1 for _, _, wy1, _, wy2 in words]
    median_h = float(np.median(heights)) if heights else 15.0
    row_threshold = max(median_h * 0.6, 5.0)
    # Group by row (y)
    by_y: list[tuple[float, list[tuple[str, int, int, int, int]]]] = []
    sorted_words = sorted(words, key=lambda w: (w[2] + w[4]) / 2)
    current_y = (sorted_words[0][2] + sorted_words[0][4]) / 2
    current_row: list[tuple[str, int, int, int, int]] = [sorted_words[0]]
    for w in sorted_words[1:]:
        cy = (w[2] + w[4]) / 2
        if abs(cy - current_y) <= row_threshold:
            current_row.append(w)
        else:
            by_y.append((current_y, current_row))
            current_y = cy
            current_row = [w]
    if current_row:
        by_y.append((current_y, current_row))
    # Sort rows by y
    by_y.sort(key=lambda p: p[0])
    # Within each row, cluster by x (column); insert empty cells when gap is large (whitespace)
    grid: list[list[str]] = []
    for _, row_words in by_y:
        row_words_sorted = sorted(row_words, key=lambda w: (w[1] + w[3]) / 2)
        widths = [w[3] - w[1] for w in row_words_sorted]
        median_w = float(np.median(widths)) if widths else 20.0
        col_gap_threshold = max(median_w * 1.2, 15.0)
        empty_col_gap = max(col_gap_threshold * 2.0, 30.0)  # gap above this -> insert empty column(s)
        row_entries: list[tuple[str, float]] = []  # (cell_text, gap_since_previous)
        current_cell: list[str] = [row_words_sorted[0][0]]
        last_x2 = row_words_sorted[0][3]
        for w in row_words_sorted[1:]:
            text, x1, _, x2, _ = w
            gap = x1 - last_x2
            if gap >= col_gap_threshold:
                row_entries.append((" ".join(current_cell).strip(), gap))
                current_cell = [text]
            else:
                current_cell.append(text)
            last_x2 = x2
        row_entries.append((" ".join(current_cell).strip(), 0.0))  # first logical cell has no gap before
        # Build row inserting empty columns when gap before this cell is large (gap_after previous cell)
        row_cells = []
        for i, (cell_text, gap_after) in enumerate(row_entries):
            if i > 0 and row_entries[i - 1][1] >= empty_col_gap:
                row_cells.append("")
            row_cells.append(cell_text)
        grid.append(row_cells)
    # Normalize to rectangular grid (same number of columns per row)
    max_cols = max(len(row) for row in grid) if grid else 0
    grid_cells = [row + [""] * (max_cols - len(row)) for row in grid]
    return grid_cells, []


def _ai_grid_from_vision(
    pil_image: Image.Image,
    words: list[tuple[str, int, int, int, int]],
) -> tuple[list[list[str]], list[tuple[int, int, int, int]]] | None:
    """Call OpenAI Vision to get (text, row, col) per cell; build grid_cells. Returns None on failure."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
    except Exception:
        return None
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    buf = BytesIO()
    pil_image.save(buf, format="PNG")
    b64 = base64.standard_b64encode(buf.getvalue()).decode("ascii")
    words_summary = json.dumps([{"text": w[0], "x": (w[1] + w[3]) / 2, "y": (w[2] + w[4]) / 2} for w in words[:200]])
    prompt = (
        "This image is a form or table. For each distinct text element or cell (e.g. a single word like TENANT, USE, FLOOR, or a short phrase), assign a row and column index (0-based). "
        "Words on the same horizontal line but clearly separated should have the SAME row and DIFFERENT columns. "
        "If there is significant horizontal whitespace between two text elements on the same row, use NON-ADJACENT column indices: leave column indices in between empty (e.g. TENANT col 0, USE col 2, FLOOR col 4 so columns 1 and 3 are empty). "
        "Return ONLY valid JSON: an array of objects with keys \"text\", \"row\", \"col\". Example: [{\"text\":\"TENANT\",\"row\":0,\"col\":0},{\"text\":\"USE\",\"row\":0,\"col\":2}]."
    )
    try:
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "user", "content": [
                    {"type": "text", "text": prompt + " Detected words (x,y): " + words_summary[:1500]},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ]},
            ],
            max_tokens=4096,
        )
        text = (resp.choices[0].message.content or "").strip()
    except Exception:
        return None
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        text = m.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list):
        return None
    cells_list: list[tuple[str, int, int]] = []
    for item in data:
        if isinstance(item, dict) and "text" in item and "row" in item and "col" in item:
            t = str(item["text"]).strip()
            r = int(item["row"])
            c = int(item["col"])
            if t:
                cells_list.append((t, r, c))
    if not cells_list:
        return None
    max_r = max(c[1] for c in cells_list)
    max_c = max(c[2] for c in cells_list)
    grid = [["" for _ in range(max_c + 1)] for _ in range(max_r + 1)]
    for t, r, c in cells_list:
        if 0 <= r <= max_r and 0 <= c <= max_c:
            grid[r][c] = t
    return (grid, [])


def _ai_grid_from_vision_proportional(
    pil_image: Image.Image,
    words: list[tuple[str, int, int, int, int]],
    page_width: float,
    page_height: float,
) -> tuple[list[list[str]], list[tuple[int, int, int, int]]] | None:
    """
    Call OpenAI Vision for (text, row, col) with row/col proportional to position (0..num_rows-1, 0..num_cols-1)
    and expects_input; build position-based grid and reserve blank at (r, c+1) for form prompts.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
    except Exception:
        return None
    num_rows = max(GRID_MIN_ROWS, round(page_height / GRID_ROWS_PER_PX))
    num_cols = max(GRID_MIN_COLS, round(page_width / GRID_COLS_PER_PX))
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    buf = BytesIO()
    pil_image.save(buf, format="PNG")
    b64 = base64.standard_b64encode(buf.getvalue()).decode("ascii")
    words_summary = json.dumps([{"text": w[0], "x": (w[1] + w[3]) / 2, "y": (w[2] + w[4]) / 2} for w in words[:200]])
    prompt = (
        f"This image is a form or table. Map each distinct text element to a grid with {num_rows} rows and {num_cols} columns. "
        "Alignment rules: elements on the same horizontal line must have the SAME row index. "
        "Elements that are left-aligned (same vertical column on the page) must have the SAME column index. "
        "Use row and column indices that reflect this structure: same row for same line, same column for same left edge. "
        "Top-left is (0,0); bottom-right is (row near " + str(num_rows - 1) + ", col near " + str(num_cols - 1) + "). "
        "If there is horizontal whitespace between elements on the same row, use non-adjacent column indices. "
        "For each element that is a form prompt (label) expecting user input on the right (with a line or space), set expects_input to true; otherwise false (e.g. page numbers, titles). "
        "Return ONLY valid JSON: array of objects with keys \"text\", \"row\", \"col\" (0-based integers in range), \"expects_input\" (boolean). "
        "Example: [{\"text\":\"TENANT\",\"row\":0,\"col\":0,\"expects_input\":false},{\"text\":\"BUILDING ADDRESS\",\"row\":2,\"col\":0,\"expects_input\":true}]."
    )
    try:
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "user", "content": [
                    {"type": "text", "text": prompt + " Detected words (x,y): " + words_summary[:1500]},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ]},
            ],
            max_tokens=4096,
        )
        text = (resp.choices[0].message.content or "").strip()
    except Exception:
        return None
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        text = m.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list):
        return None
    grid = [["" for _ in range(num_cols)] for _ in range(num_rows)]
    reserved: set[tuple[int, int]] = set()
    for item in data:
        if not isinstance(item, dict) or "text" not in item or "row" not in item or "col" not in item:
            continue
        t = str(item["text"]).strip()
        if not t:
            continue
        r = int(item["row"])
        c = int(item["col"])
        expects_input = item.get("expects_input") is True
        r = max(0, min(r, num_rows - 1))
        c = max(0, min(c, num_cols - 1))
        while (r, c) in reserved and c < num_cols - 1:
            c += 1
        if (r, c) in reserved:
            continue
        existing = grid[r][c].strip()
        if existing:
            grid[r][c] = existing + " " + t
        else:
            grid[r][c] = t
        if expects_input and c + 1 < num_cols:
            reserved.add((r, c + 1))
            grid[r][c + 1] = ""
    return (grid, [])


# --- Table detection (main data-entry grid) for fallback path ---
def _detect_table_from_image(
    pil_image: Image.Image,
    words: list[tuple[str, int, int, int, int]],
) -> tuple[tuple[float, float, float, float], int, int, list[str]] | None:
    """
    Detect the main data-entry table: bbox, num_columns, num_data_rows, column_headers (left-to-right).
    Uses heuristic only (no Vision); header row + inferred table below.
    Returns None if no table detected.
    """
    return _detect_table_heuristic(words, pil_image.size[0], pil_image.size[1])


def _detect_table_vision(
    pil_image: Image.Image,
    words: list[tuple[str, int, int, int, int]],
) -> tuple[tuple[float, float, float, float], int, int, list[str]] | None:
    """Use OpenAI Vision to detect table_bbox, num_columns, num_data_rows, column_headers. Returns None on failure."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
    except Exception:
        return None
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    buf = BytesIO()
    pil_image.save(buf, format="PNG")
    b64 = base64.standard_b64encode(buf.getvalue()).decode("ascii")
    w, h = pil_image.size[0], pil_image.size[1]
    prompt = (
        "This image may contain a form with a large data-entry table (a grid where users fill in values). "
        "If there is such a main table, reply with a JSON object containing: "
        '"table_bbox": [x1, y1, x2, y2] (bounding box of the table grid, image coordinates), '
        '"num_columns": number of columns in the table, '
        '"num_data_rows": number of data/input rows (not including the header row above the table), '
        '"column_headers": array of strings, one per column from left to right (the text labels directly above each column). '
        "If there is no such table, return {\"no_table\": true}. Return only valid JSON, no other text."
    )
    try:
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ]},
            ],
            max_tokens=1024,
        )
        text = (resp.choices[0].message.content or "").strip()
    except Exception:
        return None
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        text = m.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or data.get("no_table"):
        return None
    bbox = data.get("table_bbox")
    if not bbox or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    num_cols = int(data.get("num_columns", 0))
    num_data_rows = int(data.get("num_data_rows", 0))
    headers = data.get("column_headers")
    if isinstance(headers, list):
        header_texts = [str(h).strip() for h in headers if str(h).strip()]
    else:
        header_texts = []
    if num_cols < 1 or num_data_rows < 1 or x2 <= x1 or y2 <= y1:
        return None
    # Clamp bbox to image
    x1 = max(0, min(x1, w))
    x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h))
    y2 = max(0, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return None
    return ((x1, y1, x2, y2), num_cols, num_data_rows, header_texts)


def _detect_table_heuristic(
    words: list[tuple[str, int, int, int, int]],
    page_width: float,
    page_height: float,
) -> tuple[tuple[float, float, float, float], int, int, list[str]] | None:
    """
    Heuristic: find a horizontal band of words (candidate header row), infer table below from x-span.
    Returns (table_bbox, num_cols, num_data_rows, header_texts) or None.
    """
    if not words or page_width <= 0 or page_height <= 0:
        return None
    # Group words by y (row)
    sorted_by_y = sorted(words, key=lambda w: (w[2] + w[4]) / 2)
    heights = [w[4] - w[2] for w in words]
    median_h = float(np.median(heights)) if heights else 15.0
    row_threshold = max(median_h * 0.8, 8.0)
    rows: list[list[tuple[str, int, int, int, int]]] = []
    current_row = [sorted_by_y[0]]
    current_y = (sorted_by_y[0][2] + sorted_by_y[0][4]) / 2
    for w in sorted_by_y[1:]:
        cy = (w[2] + w[4]) / 2
        if abs(cy - current_y) <= row_threshold:
            current_row.append(w)
        else:
            rows.append(current_row)
            current_row = [w]
            current_y = cy
    if current_row:
        rows.append(current_row)
    # Find a row with several words (likely header row) in the upper-mid part of the page
    best_row: list[tuple[str, int, int, int, int]] | None = None
    best_score = 0
    for row in rows:
        if len(row) < 3:
            continue
        y_center = sum(w[2] + w[4] for w in row) / (2 * len(row))
        # Prefer rows in upper half but not at the very top (e.g. 15%–55% from top)
        if y_center < page_height * 0.15 or y_center > page_height * 0.6:
            continue
        # Score by number of words (more = more likely header row)
        score = len(row)
        if score > best_score:
            best_score = score
            best_row = row
    if best_row is None or len(best_row) < 3:
        return None
    xs = sorted(w[1] for w in best_row)
    x1_span = xs[0]
    x2_span = xs[-1] + max(w[3] - w[1] for w in best_row)
    y_header = (min(w[2] for w in best_row) + max(w[4] for w in best_row)) / 2
    # Table below: from just below header to some fraction of page
    table_y1 = y_header + median_h * 1.5
    table_y2 = min(page_height * 0.85, table_y1 + page_height * 0.4)
    table_x1 = max(0, x1_span - 10)
    table_x2 = min(page_width, x2_span + 10)
    best_row_sorted = sorted(best_row, key=lambda w: (w[1] + w[3]) / 2)
    num_cols = len(best_row_sorted)
    header_texts = [w[0].strip() for w in best_row_sorted]
    # Estimate data rows (e.g. 10–20 for a typical form)
    table_height = table_y2 - table_y1
    num_data_rows = max(5, min(30, int(table_height / max(median_h * 1.5, 12))))
    return ((float(table_x1), float(table_y1), float(table_x2), float(table_y2)), num_cols, num_data_rows, header_texts)


def _build_grid_with_table(
    words: list[tuple[str, int, int, int, int]],
    page_width: float,
    page_height: float,
    table_bbox: tuple[float, float, float, float],
    num_cols: int,
    num_data_rows: int,
    header_texts: list[str],
    h_lines: list[tuple[float, float, float, float]] | None = None,
) -> tuple[list[list[str]], list[tuple[int, int, int, int]], tuple[int, int, int, int]]:
    """
    Build grid with a table block: rows above (form fields), header row + num_data_rows data rows, rows below.
    header_texts placed in header row, one per column; table body empty. Other words placed above/below by position.
    """
    x1, y1, x2, y2 = table_bbox
    page_width = max(page_width, 1.0)
    page_height = max(page_height, 1.0)
    # Column boundaries for table (equal split)
    col_width = (x2 - x1) / num_cols if num_cols else 0
    table_col_boundaries = [x1 + col_width * i for i in range(num_cols + 1)]

    # Words above table (y_center < y1) and below (y_center > y2)
    above: list[tuple[str, int, int, int, int]] = []
    below: list[tuple[str, int, int, int, int]] = []
    header_words: list[tuple[str, int, int, int, int]] = []
    for w in words:
        _, wx1, wy1, wx2, wy2 = w
        cy = (wy1 + wy2) / 2
        if cy < y1:
            above.append(w)
        elif cy > y2:
            below.append(w)
        else:
            header_words.append(w)

    # Build baselines for above and below
    def _baselines_from_groups(groups: list[tuple[str, int, int, int, int]], thresh: float) -> list[float]:
        if not groups:
            return []
        y_centers = sorted(set((g[2] + g[4]) / 2 for g in groups))
        out = [y_centers[0]]
        for y in y_centers[1:]:
            if y - out[-1] <= thresh:
                continue
            out.append(y)
        return out

    median_h = 15.0
    if words:
        heights = [w[4] - w[2] for w in words]
        median_h = float(np.median(heights))
    merge_y = max(median_h * 0.6, 5.0)
    above_baselines = _baselines_from_groups(above, merge_y)
    below_baselines = _baselines_from_groups(below, merge_y)
    rows_above = max(1, len(above_baselines))
    rows_below = max(1, len(below_baselines))
    table_start_row = rows_above
    total_rows = rows_above + 1 + num_data_rows + rows_below
    grid: list[list[str]] = [["" for _ in range(num_cols)] for _ in range(total_rows)]

    # Header row: place header_texts in columns 0..num_cols-1 (clip if needed)
    for c, text in enumerate(header_texts):
        if c < num_cols:
            grid[table_start_row][c] = text

    # Group above/below into cells to avoid overwriting
    def _place_groups(
        groups: list[tuple[str, int, int, int, int]],
        baselines: list[float],
        row_offset: int,
        num_rows: int,
    ) -> None:
        for text, wx1, wy1, wx2, wy2 in groups:
            cy = (wy1 + wy2) / 2
            r_idx = _snap_to_nearest(cy, baselines) if baselines else 0
            r = row_offset + max(0, min(r_idx, num_rows - 1))
            c = 0
            for i in range(len(table_col_boundaries) - 1):
                if table_col_boundaries[i] <= (wx1 + wx2) / 2 <= table_col_boundaries[i + 1]:
                    c = i
                    break
            else:
                c = min(int((wx1 + wx2) / 2 / max(col_width, 1)) % num_cols, num_cols - 1) if col_width else 0
            c = max(0, min(c, num_cols - 1))
            while c < num_cols and grid[r][c].strip():
                c += 1
            if c < num_cols:
                grid[r][c] = text

    above_groups = _group_words_into_cells(above)
    below_groups = _group_words_into_cells(below)
    _place_groups(above_groups, above_baselines, 0, rows_above)
    _place_groups(below_groups, below_baselines, table_start_row + 1 + num_data_rows, rows_below)

    # 1-based table_region: header row + data rows (r1, c1, r2, c2)
    table_region = (table_start_row + 1, 1, table_start_row + 1 + num_data_rows, num_cols)
    return grid, [], table_region


def grid_from_words_and_image(
    pil_image: Image.Image,
    words: list[tuple[str, int, int, int, int]] | None = None,
    h_lines: list[tuple[float, float, float, float]] | None = None,
) -> tuple[list[list[str]], list[tuple[int, int, int, int]], tuple[int, int, int, int] | None]:
    """
    Get grid_cells, merges, and optional table_region (1-based r1,c1,r2,c2). Tries table detection first;
    then Vision proportional; else position-based heuristic. When no table is used, table_region is None.
    """
    if words is None:
        _ensure_tesseract()
        words = _ocr_word_boxes(pil_image)
    w, h = pil_image.size[0], pil_image.size[1]
    # Prefer table-aware grid so the large grid is represented by spaces of cells
    table_info = _detect_table_from_image(pil_image, words)
    if table_info is not None:
        table_bbox, num_cols, num_data_rows, header_texts = table_info
        grid_cells, merges, table_region = _build_grid_with_table(
            words, float(w), float(h), table_bbox, num_cols, num_data_rows, header_texts, h_lines
        )
        return grid_cells, merges, table_region
    # No Vision grid; use position-based heuristic only
    grid_cells, merges = _position_based_grid_from_words(words, float(w), float(h), h_lines)
    grid_cells = _apply_header_cell_improvements_for_grid(grid_cells)
    return grid_cells, merges, None


# --- Unified token extraction (pdfplumber for digital PDF, OCR for scanned/image) ---
PDF_TO_IMAGE_SCALE = 150.0 / 72.0  # PDF points (72 DPI) -> image pixels (150 DPI)


def _tokens_from_pdfplumber_page(pdfplumber_page: Any, img_w: int, img_h: int) -> list[tuple[str, int, int, int, int]]:
    """Extract words from pdfplumber page and scale bboxes to image pixel coords. Returns (text, x1, y1, x2, y2)."""
    words_raw = pdfplumber_page.extract_words() or []
    out: list[tuple[str, int, int, int, int]] = []
    for w in words_raw:
        text = (w.get("text") or "").strip()
        if not text:
            continue
        x0 = float(w.get("x0", 0))
        top = float(w.get("top", 0))
        x1 = float(w.get("x1", 0))
        bottom = float(w.get("bottom", 0))
        if x1 <= x0 or bottom <= top:
            continue
        # Scale PDF points -> image pixels; clip to image
        x1_i = max(0, min(img_w, int(round(x0 * PDF_TO_IMAGE_SCALE))))
        y1_i = max(0, min(img_h, int(round(top * PDF_TO_IMAGE_SCALE))))
        x2_i = max(0, min(img_w, int(round(x1 * PDF_TO_IMAGE_SCALE))))
        y2_i = max(0, min(img_h, int(round(bottom * PDF_TO_IMAGE_SCALE))))
        if x2_i > x1_i and y2_i > y1_i:
            out.append((text, x1_i, y1_i, x2_i, y2_i))
    return out


def get_tokens_for_page(
    page_image_pil: Image.Image,
    page_number: int = 1,
    pdfplumber_page: Any = None,
) -> tuple[list[tuple[str, int, int, int, int]], bool]:
    """
    Unified token extraction. Returns (tokens, is_digital).
    tokens = list of (text, x1, y1, x2, y2) in image pixel coordinates.
    If pdfplumber_page is provided, use it (digital); else OCR (scanned/image).
    """
    w, h = page_image_pil.size[0], page_image_pil.size[1]
    if pdfplumber_page is not None:
        tokens = _tokens_from_pdfplumber_page(pdfplumber_page, w, h)
        return (tokens, True)
    tokens = _ocr_word_boxes(page_image_pil)
    return (tokens, False)


# --- OCR word boxes ---
def _ocr_word_boxes(pil_image: Image.Image) -> list[tuple[str, int, int, int, int]]:
    _ensure_tesseract()
    data = pytesseract.image_to_data(pil_image, output_type=pytesseract.Output.DICT)
    words = []
    n = len(data["text"])
    for i in range(n):
        t = (data["text"] or [""])[i]
        if not (t and str(t).strip()):
            continue
        x = data["left"][i]
        y = data["top"][i]
        w = data["width"][i]
        h = data["height"][i]
        words.append((str(t).strip(), x, y, x + w, y + h))
    return words


def _point_in_bbox(px: float, py: float, bbox: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = bbox
    return x1 <= px <= x2 and y1 <= py <= y2


def _assign_words_to_cells(
    words: list[tuple[str, int, int, int, int]],
    cells: list[list[tuple[int, int, int, int]]],
) -> tuple[list[list[str]], list[tuple[int, int, int, int]], list[tuple[str, int, int, int, int]]]:
    """Return (grid_cells 2D of text, merges as list of (r1,c1,r2,c2) 1-based, unassigned_tokens)."""
    if not cells:
        return [], [], list(words)
    rows, cols = len(cells), len(cells[0])
    grid: list[list[list[str]]] = [[[] for _ in range(cols)] for _ in range(rows)]
    unassigned: list[tuple[str, int, int, int, int]] = []
    # Reading order: sort tokens by (y_center, x_center) so per-cell concatenation is top-to-bottom, left-to-right
    sorted_words = sorted(
        words,
        key=lambda w: ((w[2] + w[4]) / 2, (w[1] + w[3]) / 2),
    )
    for word, wx1, wy1, wx2, wy2 in sorted_words:
        cx = (wx1 + wx2) / 2
        cy = (wy1 + wy2) / 2
        assigned = False
        for ri, row in enumerate(cells):
            for ci, bbox in enumerate(row):
                if _point_in_bbox(cx, cy, bbox):
                    grid[ri][ci].append(word)
                    assigned = True
                    break
            if assigned:
                break
        if not assigned:
            unassigned.append((word, wx1, wy1, wx2, wy2))
    # Flatten each cell to a single string
    grid_cells: list[list[str]] = []
    for row in grid:
        grid_cells.append([" ".join(cell).strip() for cell in row])
    # Header alignment: for the first row of the table region, reassign words to columns by x (column boundaries)
    grid_cells = _align_table_header_row(words, cells, grid_cells)
    merges: list[tuple[int, int, int, int]] = []
    return grid_cells, merges, unassigned


def _align_table_header_row(
    words: list[tuple[str, int, int, int, int]],
    cells: list[list[tuple[int, int, int, int]]],
    grid_cells: list[list[str]],
) -> list[list[str]]:
    """
    Find the table region (largest contiguous block of rows with same column count). For the first row of that block
    (header row), reassign words to columns by horizontal position (column bbox x-range contains word x-center).
    Returns updated grid_cells.
    """
    if not cells or not grid_cells or len(cells) != len(grid_cells):
        return grid_cells
    rows, cols = len(cells), len(cells[0])
    # Majority column count
    col_counts = [len(row) for row in cells]
    if not col_counts:
        return grid_cells
    majority_cols = max(set(col_counts), key=col_counts.count)
    # Largest contiguous block of rows with majority_cols columns
    table_start = 0
    table_len = 0
    i = 0
    while i < rows:
        if len(cells[i]) != majority_cols:
            i += 1
            continue
        j = i
        while j < rows and len(cells[j]) == majority_cols:
            j += 1
        if j - i > table_len:
            table_len = j - i
            table_start = i
        i = j
    if table_len < 2:
        return grid_cells
    header_row_idx = table_start
    # Y-range of header row with a vertical margin so we also capture words slightly above the top grid line.
    cell_bbox = cells[header_row_idx][0]
    hy1, hy2 = cell_bbox[1], cell_bbox[3]
    # Compute a margin based on typical word height so we can extend the header band upward/downward a bit.
    if words:
        heights = [wy2 - wy1 for _, _wx1, wy1, _wx2, wy2 in words]
        median_h = float(np.median(heights)) if heights else 15.0
    else:
        median_h = 15.0
    margin = max(median_h * 0.8, 8.0)
    band_y1 = hy1 - margin
    band_y2 = hy2 + margin
    # Words whose y-center falls in the expanded header band
    header_words: list[tuple[str, float, float]] = []
    for word, wx1, wy1, wx2, wy2 in words:
        cy = (wy1 + wy2) / 2
        if band_y1 <= cy <= band_y2:
            header_words.append((word, (wx1 + wx2) / 2, (wy1 + wy2) / 2))
    if not header_words:
        return grid_cells
    # Assign each header word to column whose bbox x-range contains word x-center
    new_header_cells: list[list[str]] = [[] for _ in range(majority_cols)]
    for word_text, cx, _cy in header_words:
        for c in range(majority_cols):
            bbox = cells[header_row_idx][c]
            x1, x2 = bbox[0], bbox[2]
            if x1 <= cx <= x2:
                new_header_cells[c].append(word_text)
                break
    # Build new header row strings
    result = [row[:] for row in grid_cells]
    for c in range(majority_cols):
        result[header_row_idx][c] = " ".join(new_header_cells[c]).strip()
    return result


# --- Header cell improvements: merge multi-line headers, split concatenated ---
CONCATENATED_HEADER_MIN_LENGTH = 30
KNOWN_HEADER_PHRASES = (
    "AREA/SF", "BASE RENT", "BASE", "RENT", "AMORTIZED", "CONCESSIONS", "LEASE START", "LEASE", "START",
    "DATE", "TERM", "OP EXP", "OP", "EXP", "PASS-THRU", "RE TAX", "RE", "TAX", "EXPENSES", "TENANT PAYS",
    "COMM", "RATE", "RENEWAL OPTION", "RENEWAL", "OPTION", "NUMBER YRS", "USE", "FLOOR", "TENANT",
)


def _merge_multiline_header_band(
    grid_cells: list[list[str]],
    table_start_row: int,
    num_header_rows: int,
    num_cols: int,
) -> None:
    """Merge header band rows column-wise into the first row; clear the following header rows. Mutates grid_cells."""
    if num_header_rows <= 1 or table_start_row + num_header_rows > len(grid_cells):
        return
    for c in range(num_cols):
        parts: list[str] = []
        for r in range(num_header_rows):
            row_idx = table_start_row + r
            if row_idx < len(grid_cells) and c < len(grid_cells[row_idx]):
                t = grid_cells[row_idx][c].strip()
                if t:
                    parts.append(t)
        combined = " ".join(parts).strip()
        if table_start_row < len(grid_cells) and c < len(grid_cells[table_start_row]):
            grid_cells[table_start_row][c] = combined
        for r in range(1, num_header_rows):
            row_idx = table_start_row + r
            if row_idx < len(grid_cells) and c < len(grid_cells[row_idx]):
                grid_cells[row_idx][c] = ""


def _looks_like_label(text: str) -> bool:
    """True if text looks like a header/label (no dollar amounts, no long numeric string)."""
    if not text or len(text) > 80:
        return False
    if "$" in text or (len(text) >= 8 and text.replace(".", "").replace(",", "").isdigit()):
        return False
    return True


def _detect_header_band_size(
    grid_cells: list[list[str]],
    table_start: int,
    table_len: int,
    num_cols: int,
    max_header_rows: int = 3,
) -> int:
    """Return number of consecutive rows at table_start to treat as header band (1..max_header_rows)."""
    if table_len < 2 or table_start >= len(grid_cells):
        return 1
    num_header_rows = 1
    for r in range(1, min(max_header_rows, table_len)):
        row_idx = table_start + r
        if row_idx >= len(grid_cells):
            break
        row = grid_cells[row_idx]
        # Include this row if it has text in same column range and looks like labels
        has_label = False
        for c in range(min(num_cols, len(row))):
            t = row[c].strip()
            if t and _looks_like_label(t):
                has_label = True
                break
        if has_label:
            num_header_rows = r + 1
        else:
            break
    return num_header_rows


def _is_concatenated_header_cell(text: str, min_length: int = CONCATENATED_HEADER_MIN_LENGTH) -> bool:
    """True if cell text looks like multiple column headers concatenated."""
    t = (text or "").strip()
    if len(t) < min_length:
        return False
    # Count how many known header phrases appear (case-insensitive)
    upper = t.upper()
    count = sum(1 for p in KNOWN_HEADER_PHRASES if p.upper() in upper)
    return count >= 2


def _split_concatenated_header_cell_vision(cell_text: str, num_columns: int) -> list[str] | None:
    """Use OpenAI Vision to split concatenated header string into exactly num_columns labels. Returns None on failure."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key or num_columns < 1:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
    except Exception:
        return None
    prompt = (
        f'This string is multiple column headers concatenated with spaces. Split it into exactly {num_columns} column header labels. '
        f'Return ONLY a JSON array of {num_columns} strings, one per column, in order left to right. '
        f'Example: ["AREA/SF", "BASE RENT", "AMORTIZED CONCESSIONS", ...]. String to split: "{cell_text[:500]}"'
    )
    try:
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024,
        )
        text = (resp.choices[0].message.content or "").strip()
    except Exception:
        return None
    m = re.search(r"\[[\s\S]*\]", text)
    if not m:
        return None
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(arr, list) or len(arr) != num_columns:
        return None
    return [str(x).strip() for x in arr if str(x).strip()]


def _split_concatenated_header_cell_heuristic(cell_text: str, num_columns: int) -> list[str]:
    """Heuristic split: by known phrases (longest first), then pad or merge to reach num_columns."""
    t = (cell_text or "").strip()
    if not t or num_columns <= 0:
        return []
    # Sort phrases by length descending so we match "BASE RENT" before "BASE" and "RENT"
    phrases = sorted(set(KNOWN_HEADER_PHRASES), key=lambda p: -len(p))
    parts: list[str] = []
    remaining = t
    while remaining and len(parts) < num_columns:
        remaining_stripped = remaining.lstrip()
        if not remaining_stripped:
            break
        # Find earliest match of any phrase (in original case) in remaining
        best_start = -1
        best_end = -1
        best_phrase = ""
        for phrase in phrases:
            idx = remaining_stripped.upper().find(phrase.upper())
            if idx >= 0 and (best_start < 0 or idx < best_start):
                best_start = idx
                best_end = idx + len(phrase)
                best_phrase = remaining_stripped[idx : idx + len(phrase)]
        if best_start < 0:
            # No phrase match: take next word or rest
            words = remaining_stripped.split()
            if words:
                parts.append(words[0])
                remaining = remaining_stripped[len(words[0]):].lstrip()
            else:
                break
        else:
            parts.append(best_phrase.strip())
            remaining = remaining_stripped[best_end:].lstrip()
    # Redistribute to exactly num_columns: merge if too many, pad if too few
    if len(parts) > num_columns:
        per = len(parts) // num_columns
        parts = [
            " ".join(parts[i * per : (i + 1) * per if i < num_columns - 1 else len(parts)])
            for i in range(num_columns)
        ]
    while len(parts) < num_columns:
        parts.append("")
    return parts[:num_columns]


def _split_concatenated_header_cell(cell_text: str, num_columns: int) -> list[str]:
    """Split concatenated header into num_columns strings. Heuristic only (no Vision)."""
    if num_columns <= 0:
        return []
    return _split_concatenated_header_cell_heuristic(cell_text, num_columns)


def _apply_header_cell_improvements(
    grid_cells: list[list[str]],
    table_start: int,
    table_len: int,
    num_cols: int,
    table_region_1based: tuple[int, int, int, int] | None,
) -> tuple[list[list[str]], tuple[int, int, int, int] | None]:
    """
    Merge multi-line header band, then split any concatenated header cell. Returns (grid_cells, table_region).
    Mutates grid_cells in place for merge; may return a new grid if columns are inserted for split.
    """
    if not grid_cells or table_len < 2 or table_start >= len(grid_cells):
        return grid_cells, table_region_1based
    header_row_idx = table_start
    num_header_rows = _detect_header_band_size(grid_cells, table_start, table_len, num_cols)
    _merge_multiline_header_band(grid_cells, table_start, num_header_rows, num_cols)

    # Detect concatenated header cell: header row has fewer non-empty than num_cols and one long cell
    header_row = grid_cells[header_row_idx]
    non_empty_count = sum(1 for c in range(min(num_cols, len(header_row))) if header_row[c].strip())
    long_cell_col = -1
    for c in range(min(num_cols, len(header_row))):
        if _is_concatenated_header_cell(header_row[c]):
            long_cell_col = c
            break
    if non_empty_count >= num_cols or long_cell_col < 0:
        return grid_cells, table_region_1based
    num_parts = num_cols - non_empty_count + 1
    if num_parts <= 0:
        return grid_cells, table_region_1based
    long_text = header_row[long_cell_col]
    parts = _split_concatenated_header_cell(long_text, num_parts)
    if len(parts) != num_parts:
        return grid_cells, table_region_1based
    # Insert (num_parts - 1) columns after long_cell_col
    insert_count = num_parts - 1
    new_grid: list[list[str]] = []
    for r, row in enumerate(grid_cells):
        row = list(row)
        # Ensure row has at least long_cell_col + 1 elements
        while len(row) <= long_cell_col:
            row.append("")
        if r == header_row_idx:
            new_row = row[: long_cell_col] + parts + row[long_cell_col + 1 :]
        else:
            new_row = row[: long_cell_col + 1] + [""] * insert_count + row[long_cell_col + 1 :]
        new_grid.append(new_row)
    new_num_cols = num_cols + insert_count
    new_region = table_region_1based
    if table_region_1based is not None:
        r1, c1, r2, c2 = table_region_1based
        new_region = (r1, c1, r2, new_num_cols)
    return new_grid, new_region


def _apply_header_cell_improvements_for_grid(
    grid_cells: list[list[str]],
) -> list[list[str]]:
    """
    For grids without a known table region (position-based or Vision proportional path): merge top 1-3 rows
    into row 0 (header band), then split any concatenated header cell if inferable. Returns grid_cells.
    """
    if not grid_cells or len(grid_cells) < 2:
        return grid_cells
    num_cols = max(len(row) for row in grid_cells) if grid_cells else 0
    if num_cols <= 0:
        return grid_cells
    # Normalize row lengths
    for row in grid_cells:
        while len(row) < num_cols:
            row.append("")
    # Detect header band at top (1-3 rows that look like labels)
    num_header_rows = 1
    for r in range(1, min(3, len(grid_cells))):
        has_label = any(
            _looks_like_label(grid_cells[r][c].strip())
            for c in range(min(num_cols, len(grid_cells[r])))
            if grid_cells[r][c].strip()
        )
        if has_label:
            num_header_rows = r + 1
        else:
            break
    _merge_multiline_header_band(grid_cells, 0, num_header_rows, num_cols)
    # Optionally split: if row 0 has one long cell and we can infer more columns from row 1
    header_row = grid_cells[0]
    non_empty = sum(1 for c in range(len(header_row)) if header_row[c].strip())
    long_col = -1
    for c in range(len(header_row)):
        if _is_concatenated_header_cell(header_row[c]):
            long_col = c
            break
    inferred_cols = num_cols
    if len(grid_cells) > 1:
        inferred_cols = max(inferred_cols, sum(1 for c in range(len(grid_cells[1])) if grid_cells[1][c].strip()))
    if long_col >= 0 and non_empty < inferred_cols and inferred_cols >= 2:
        num_parts = inferred_cols - non_empty + 1
        if num_parts > 0:
            parts = _split_concatenated_header_cell(header_row[long_col], num_parts)
            if len(parts) == num_parts:
                insert_count = num_parts - 1
                new_grid = []
                for r, row in enumerate(grid_cells):
                    row = list(row)
                    while len(row) <= long_col:
                        row.append("")
                    if r == 0:
                        new_grid.append(row[:long_col] + parts + row[long_col + 1:])
                    else:
                        new_grid.append(row[: long_col + 1] + [""] * insert_count + row[long_col + 1:])
                return new_grid
    return grid_cells


def _table_region_from_cells(cells: list[list[tuple[int, int, int, int]]]) -> tuple[int, int, int, int] | None:
    """Compute 1-based table_region (r1, c1, r2, c2) from line-based cells: largest contiguous block with majority column count."""
    if not cells:
        return None
    rows, cols = len(cells), len(cells[0])
    col_counts = [len(row) for row in cells]
    majority_cols = max(set(col_counts), key=col_counts.count)
    table_start = 0
    table_len = 0
    i = 0
    while i < rows:
        if len(cells[i]) != majority_cols:
            i += 1
            continue
        j = i
        while j < rows and len(cells[j]) == majority_cols:
            j += 1
        if j - i > table_len:
            table_len = j - i
            table_start = i
        i = j
    if table_len < 2:
        return None
    return (table_start + 1, 1, table_start + table_len, majority_cols)


# --- OpenAI post-processing ONLY: merges + header detection (strict JSON, no hallucination) ---
def _openai_postprocess_grid(
    grid_cells: list[list[str]],
) -> tuple[list[tuple[int, int, int, int]], int | None, list[str] | None]:
    """
    Call OpenAI with strict JSON schema to get merges and header info only.
    Returns (merges 1-based, header_row_index 0-based or None, column_headers or None).
    Validates all indices against grid bounds; no new content.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return [], None, None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
    except Exception:
        return [], None, None
    num_rows = len(grid_cells)
    num_cols = max(len(row) for row in grid_cells) if grid_cells else 0
    if num_rows == 0 or num_cols == 0:
        return [], None, None

    # Serialize grid for prompt (first 50 rows, truncated cells)
    grid_preview = json.dumps([[str(c)[:80] for c in row[:20]] for row in grid_cells[:50]])

    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "grid_postprocess",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "merges": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 4,
                            "maxItems": 4,
                        },
                        "description": "List of merge ranges [r1, c1, r2, c2] 1-based, only referencing existing rows and columns",
                    },
                    "header_row_index": {
                        "type": "integer",
                        "description": "0-based row index of header row, or -1 if none",
                    },
                    "column_headers": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "One string per column, only existing cell text or empty string; length must match column count",
                    },
                },
                "required": ["merges", "header_row_index"],
                "additionalProperties": False,
            },
        },
    }

    prompt = (
        f"Given this table grid (JSON array of rows, each row is array of cell strings), "
        f"output ONLY: (1) merges: list of [r1, c1, r2, c2] in 1-based indices for cells that should be merged; "
        f"(2) header_row_index: 0-based row index of the header row, or -1 if none; "
        f"(3) optionally column_headers: array of strings, one per column (use existing cell text or empty string). "
        f"Grid has {num_rows} rows and {num_cols} columns. Do not add new rows or columns. "
        f"Grid preview: {grid_preview[:2000]}"
    )
    try:
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024,
            response_format=schema,
        )
        text = resp.choices[0].message.content or "{}"
    except Exception:
        return [], None, None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return [], None, None
    merges_out: list[tuple[int, int, int, int]] = []
    for m in data.get("merges") or []:
        if isinstance(m, (list, tuple)) and len(m) == 4:
            r1, c1, r2, c2 = int(m[0]), int(m[1]), int(m[2]), int(m[3])
            if 1 <= r1 <= r2 <= num_rows and 1 <= c1 <= c2 <= num_cols:
                merges_out.append((r1, c1, r2, c2))
    hri = data.get("header_row_index")
    header_row_index: int | None = None
    if isinstance(hri, int) and 0 <= hri < num_rows:
        header_row_index = hri
    elif isinstance(hri, int) and hri == -1:
        pass
    column_headers = data.get("column_headers")
    if isinstance(column_headers, list):
        if len(column_headers) != num_cols:
            column_headers = None
        else:
            column_headers = [str(x).strip()[:200] for x in column_headers]
    else:
        column_headers = None
    return merges_out, header_row_index, column_headers


def extract_layout(
    image_bytes_or_path: bytes | str,
    page_number: int = 1,
    tokens: list[tuple[str, int, int, int, int]] | None = None,
    pdfplumber_page: Any = None,
    debug_images: bool | None = None,
) -> dict[str, Any]:
    """
    Run layout pipeline on one page image. Returns a page dict with grid_cells and merges
    when structure is detected; otherwise text/tables for fallback.
    Optional: tokens (pre-extracted), pdfplumber_page (for digital PDF), debug_images (or DEBUG_IMAGES env).
    """
    if isinstance(image_bytes_or_path, bytes):
        pil_image = Image.open(BytesIO(image_bytes_or_path))
    else:
        pil_image = Image.open(image_bytes_or_path)
    pil_image = pil_image.convert("RGB")
    image = np.array(pil_image)
    gray = preprocess(image)
    img_h, img_w = gray.shape[:2]
    merge_gap = min(img_h, img_w) / 80

    # Unified tokens: use provided tokens or extract (pdfplumber for digital, else OCR)
    if tokens is not None:
        words = tokens
    else:
        words, _ = get_tokens_for_page(pil_image, page_number, pdfplumber_page)

    h_lines, v_lines = _get_lines(gray)
    h_lines = _merge_nearby(h_lines, True, merge_gap)
    v_lines = _merge_nearby(v_lines, False, merge_gap)

    cells = _intersections_to_cells(h_lines, v_lines, img_h, img_w)
    # Do not call OpenAI for grid inference; use position-based path when no line grid
    if not cells or len(cells) == 1:
        # No usable grid or single-row grid: use position-based grid (heuristic only, no Vision)
        grid_cells, merges, table_region = grid_from_words_and_image(pil_image, words, h_lines=h_lines)
        if os.environ.get("LAYOUT_DEBUG"):
            mode = "table-detection-or-position-grid"
            print(f"[layout] page {page_number}: {mode} (no line grid or single-row grid)")
        # OpenAI post-process for merges/header only
        extra_merges, _hri, _ch = _openai_postprocess_grid(grid_cells)
        merges = list(merges) + extra_merges
        return {
            "page_number": page_number,
            "grid_cells": grid_cells,
            "merges": merges,
            "table_region": table_region,
            "row_bottom_borders": [],
            "text": "",
            "tables": [],
            "grid_confidence": 0.0,
            "unassigned_tokens": [],
            "unassigned_token_count": 0,
        }

    grid_cells, merges, unassigned_tokens = _assign_words_to_cells(words, cells)
    table_region = _table_region_from_cells(cells)
    grid_confidence = _compute_grid_confidence(cells, len(h_lines), len(v_lines))
    if os.environ.get("LAYOUT_DEBUG"):
        mode = "line-grid-with-table" if table_region is not None else "line-grid-no-table"
        print(f"[layout] page {page_number}: {mode} (detected {len(cells)} rows from lines)")
    # Merge multi-line headers and split concatenated header cell
    if table_region is not None:
        r1, _c1, r2, majority_cols = table_region
        table_start = r1 - 1
        table_len = r2 - r1 + 1
        grid_cells, table_region = _apply_header_cell_improvements(
            grid_cells, table_start, table_len, majority_cols, table_region
        )
    # OpenAI post-process: merges + header (strict schema only)
    extra_merges, _hri, _ch = _openai_postprocess_grid(grid_cells)
    merges = list(merges) + extra_merges

    do_debug = debug_images if debug_images is not None else bool(os.environ.get("DEBUG_IMAGES"))
    debug_b64: str | None = None
    if do_debug and cells:
        debug_png = _draw_debug_grid_image(image, h_lines, v_lines, cells)
        debug_b64 = base64.standard_b64encode(debug_png).decode("ascii")

    row_bottom_borders = list(range(1, len(grid_cells) + 1))
    out: dict[str, Any] = {
        "page_number": page_number,
        "grid_cells": grid_cells,
        "merges": merges,
        "table_region": table_region,
        "row_bottom_borders": row_bottom_borders,
        "text": "",
        "tables": [],
        "grid_confidence": grid_confidence,
        "unassigned_tokens": unassigned_tokens,
        "unassigned_token_count": len(unassigned_tokens),
    }
    if debug_b64 is not None:
        out["debug_image_base64"] = debug_b64
    return out


def extract_layout_from_pil(pil_image: Image.Image, page_number: int = 1) -> dict[str, Any]:
    """Convenience: extract layout from a PIL Image."""
    buf = BytesIO()
    pil_image.save(buf, format="PNG")
    return extract_layout(buf.getvalue(), page_number=page_number)
