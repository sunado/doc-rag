"""Excel (.xlsx / .xls) converter outputting Markdown tables per sheet + embedded images."""

from __future__ import annotations

import logging
from pathlib import Path

from openpyxl import load_workbook

from doc_rag.converters.base import (
    ConversionOutput,
    make_image_placeholder,
    make_location_marker,
    rows_to_markdown_table,
)
from doc_rag.models import ExtractedImage

logger = logging.getLogger(__name__)


def convert_xlsx(source_path: Path, assets_dir: Path) -> ConversionOutput:
    """Convert an `.xlsx` workbook into Markdown tables per sheet and extract embedded images."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    wb = load_workbook(filename=str(source_path), data_only=True)
    parts: list[str] = [f"# {source_path.name}"]
    images: list[ExtractedImage] = []
    img_counter = 0

    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            loc_label = f"Sheet '{sheet_name}'"
            sheet_parts: list[str] = [
                make_location_marker(loc_label),
                f"## {loc_label}",
            ]

            raw_rows: list[list[str]] = []
            for row in ws.iter_rows(values_only=True):
                str_row = ["" if cell is None else str(cell) for cell in row]
                if any(c.strip() for c in str_row):
                    raw_rows.append(str_row)

            # Trim trailing empty columns
            if raw_rows:
                max_used_col = 0
                for r in raw_rows:
                    for idx, val in enumerate(r):
                        if val.strip():
                            max_used_col = max(max_used_col, idx + 1)
                trimmed = [r[:max_used_col] for r in raw_rows]
                md_table = rows_to_markdown_table(trimmed)
                if md_table:
                    sheet_parts.append(md_table)

            # Extract embedded images in worksheet (openpyxl internal `_images`)
            ws_images = getattr(ws, "_images", []) or []
            for xl_img in ws_images:
                try:
                    img_bytes = xl_img._data()
                    ext = getattr(xl_img, "format", "png") or "png"
                    ext = str(ext).lower().replace("jpeg", "jpg")
                    img_counter += 1
                    img_id = f"xlsx_{sheet_name}_img{img_counter:03d}"
                    safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in img_id)
                    img_file = assets_dir / f"{safe_id}.{ext}"
                    img_file.write_bytes(img_bytes)
                    placeholder = make_image_placeholder(safe_id, img_file, loc_label)
                    images.append(
                        ExtractedImage(
                            image_id=safe_id,
                            image_path=img_file,
                            source_file=source_path,
                            location_label=loc_label,
                            caption=f"Embedded image in {loc_label}",
                            placeholder_token=placeholder,
                        )
                    )
                    sheet_parts.append(placeholder)
                except Exception as exc:
                    logger.warning("Failed extracting image from %s (%s): %s", source_path.name, sheet_name, exc)

            parts.append("\n\n".join(sheet_parts))
    finally:
        wb.close()

    return ConversionOutput(markdown="\n\n".join(parts).strip() + "\n", images=images)


def convert_xls(source_path: Path, assets_dir: Path) -> ConversionOutput:
    """Convert legacy `.xls` workbook using optional `xlrd`."""
    try:
        import xlrd  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"Cannot read legacy .xls file '{source_path.name}'. "
            "Install optional dependency: `pip install xlrd` or `uv pip install -e '.[converters-extra]'`."
        ) from exc

    book = xlrd.open_workbook(str(source_path))
    parts: list[str] = [f"# {source_path.name}"]
    for sheet in book.sheets():
        loc_label = f"Sheet '{sheet.name}'"
        sheet_parts = [make_location_marker(loc_label), f"## {loc_label}"]
        rows = [
            [str(sheet.cell_value(r, c)) for c in range(sheet.ncols)]
            for r in range(sheet.nrows)
        ]
        md_table = rows_to_markdown_table(rows)
        if md_table:
            sheet_parts.append(md_table)
        parts.append("\n\n".join(sheet_parts))
    return ConversionOutput(markdown="\n\n".join(parts).strip() + "\n", images=[])
