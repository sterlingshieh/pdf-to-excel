"""Build an Excel workbook from extracted PDF page data."""

from __future__ import annotations

from io import BytesIO
from typing import Any


def build_workbook(pages_data: list[dict[str, Any]]) -> bytes:
    """
    Create an xlsx workbook with one sheet per page.
    If a page has grid_cells and merges (layout mode), writes the grid and applies merge ranges.
    Otherwise writes tables to cell blocks and/or page text to cells.
    """
    import openpyxl

    wb = openpyxl.Workbook()
    if "Sheet" in wb.sheetnames:
        del wb["Sheet"]

    for page in pages_data:
        page_number = page["page_number"]
        sheet_name = f"Page {page_number}"[:31]
        ws = wb.create_sheet(title=sheet_name)

        grid_cells = page.get("grid_cells")
        merges = page.get("merges", [])

        if grid_cells is not None and len(grid_cells) > 0:
            # Layout mode: write grid and apply merges (openpyxl uses 1-based; merges are (r1, c1, r2, c2) 1-based)
            from openpyxl.styles import Border, Side

            for r_idx, row in enumerate(grid_cells, start=1):
                for c_idx, value in enumerate(row, start=1):
                    if value is not None and str(value).strip():
                        ws.cell(row=r_idx, column=c_idx, value=value)
            for m in merges:
                if len(m) == 4:
                    r1, c1, r2, c2 = m
                    if r1 <= r2 and c1 <= c2 and (r1 < r2 or c1 < c2):
                        ws.merge_cells(start_row=r1, start_column=c1, end_row=r2, end_column=c2)

            num_cols = max(len(row) for row in grid_cells) if grid_cells else 0
            thin = Side(style="thin", color="000000")

            # Table region: apply full grid borders (outline + inner)
            table_region = page.get("table_region")
            if table_region and len(table_region) == 4:
                tr1, tc1, tr2, tc2 = table_region
                if tr1 <= tr2 and tc1 <= tc2:
                    for r in range(tr1, tr2 + 1):
                        for c in range(tc1, tc2 + 1):
                            cell = ws.cell(row=r, column=c)
                            cell.border = Border(left=thin, right=thin, top=thin, bottom=thin)

            # Row bottom borders (horizontal lines)
            row_bottom_borders = page.get("row_bottom_borders") or []
            for r in row_bottom_borders:
                if 1 <= r <= len(grid_cells):
                    n = len(grid_cells[r - 1]) if grid_cells else num_cols
                    for c in range(1, max(n, num_cols) + 1):
                        cell = ws.cell(row=r, column=c)
                        b = cell.border
                        cell.border = Border(
                            left=b.left if b else None,
                            right=b.right if b else None,
                            top=b.top if b else None,
                            bottom=thin,
                        )
            continue

        text = page.get("text", "")
        tables = page.get("tables", [])
        row = 1
        if tables:
            for table in tables:
                for r_idx, table_row in enumerate(table):
                    for c_idx, cell_value in enumerate(table_row):
                        if cell_value is not None and str(cell_value).strip():
                            ws.cell(row=row + r_idx, column=c_idx + 1, value=cell_value)
                row += len(table) + 2
        if text:
            for line in text.splitlines():
                line = line.strip()
                if line:
                    ws.cell(row=row, column=1, value=line)
                    row += 1
            row += 1

    if not wb.sheetnames:
        ws = wb.create_sheet(title="Page 1")
        ws.cell(row=1, column=1, value="(No content)")

    buffer = BytesIO()
    wb.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()
