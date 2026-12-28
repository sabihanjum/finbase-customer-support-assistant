"""PDF document loader with span-level rupee glyph repair and table extraction.

Key data-quality discovery from inspecting all six FinBase PDFs:
- PyMuPDF extracts the Indian Rupee symbol (₹) as ('ZapfDingbats', 'I'), while
  pdfplumber extracts it as 'n'. Fixing this at the font-span level restores every
  single ₹ amount accurately without corrupting normal text.
- pdfplumber detects structured tables accurately so headers stay bound to values.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fitz  # PyMuPDF
import pdfplumber

from app.config import DOCUMENT_CATEGORIES


@dataclass
class ExtractedTable:
    """A table extracted from a specific PDF page with structured rows."""

    page: int
    headers: List[str]
    rows: List[List[str]]
    bbox: Optional[Tuple[float, float, float, float]] = None

    def to_markdown(self) -> str:
        """Render the table as clean Markdown keeping header/column alignment."""
        if not self.headers and not self.rows:
            return ""
        cols = max(
            [len(self.headers)] + [len(r) for r in self.rows] if self.rows else [len(self.headers)]
        )
        headers = self.headers + [""] * (cols - len(self.headers))
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * cols) + " |",
        ]
        for row in self.rows:
            padded = row + [""] * (cols - len(row))
            lines.append("| " + " | ".join(padded) + " |")
        return "\n".join(lines)

    def to_row_sentences(self) -> str:
        """Render rows as explicit 'Header: Value' statements for semantic clarity."""
        if not self.headers or not self.rows:
            return self.to_markdown()
        lines = []
        for row in self.rows:
            pairs = []
            for idx, header in enumerate(self.headers):
                val = row[idx] if idx < len(row) else ""
                if header and val:
                    pairs.append(f"{header}: {val}")
                elif val:
                    pairs.append(val)
            if pairs:
                lines.append("; ".join(pairs) + ".")
        return "\n".join(lines)


@dataclass
class PageRecord:
    """Structured content extracted from a single PDF page."""

    page: int
    text: str
    tables: List[ExtractedTable] = field(default_factory=list)
    table_bboxes: List[Tuple[float, float, float, float]] = field(default_factory=list)


@dataclass
class DocumentRecord:
    """Complete extracted PDF document with header metadata and hash."""

    source: str
    file_path: str
    file_hash: str
    title: str
    document_code: str
    effective_date: str
    issuing_authority: str
    classification: str
    category: str
    category_label: str
    total_pages: int
    pages: List[PageRecord] = field(default_factory=list)


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hash of a PDF file for idempotent indexing."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _fix_span_text(font: str, text: str) -> str:
    """Restore corrupted Indian Rupee glyph emitted under ZapfDingbats."""
    if "ZapfDingbats" in font and text.strip() == "I":
        return text.replace("I", "₹")
    return text


def _extract_page_text_excluding_bboxes(
    page: fitz.Page,
    exclude_bboxes: List[Tuple[float, float, float, float]],
) -> str:
    """Extract text with exact span-level rupee repair, optionally skipping table regions."""
    data = page.get_text("dict")
    lines_out: List[str] = []

    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        bx0, by0, bx1, by1 = block.get("bbox", (0, 0, 0, 0))
        if exclude_bboxes and _mostly_inside_any((bx0, by0, bx1, by1), exclude_bboxes):
            continue
        for line in block.get("lines", []):
            lx0, ly0, lx1, ly1 = line.get("bbox", (0, 0, 0, 0))
            if exclude_bboxes and _mostly_inside_any((lx0, ly0, lx1, ly1), exclude_bboxes):
                continue
            spans_text = "".join(
                _fix_span_text(s.get("font", ""), s.get("text", ""))
                for s in line.get("spans", [])
            )
            cleaned = spans_text.strip()
            if cleaned:
                lines_out.append(cleaned)
    return "\n".join(lines_out)


def _mostly_inside_any(
    bbox: Tuple[float, float, float, float],
    containers: List[Tuple[float, float, float, float]],
    margin: float = 2.0,
) -> bool:
    """Check whether a text bbox lies within any detected table bbox."""
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    for tx0, ty0, tx1, ty1 in containers:
        if (tx0 - margin) <= cx <= (tx1 + margin) and (ty0 - margin) <= cy <= (ty1 + margin):
            return True
    return False


def _extract_cell_text_with_fitz(
    fitz_page: fitz.Page,
    cell_bbox: Optional[Tuple[float, float, float, float]],
    fallback_text: str,
) -> str:
    """Read a table cell via PyMuPDF span extraction so ₹ glyphs remain exact."""
    if cell_bbox is not None:
        rect = fitz.Rect(cell_bbox)
        # Slightly shrink rect to avoid catching neighboring border lines
        rect = fitz.Rect(rect.x0 + 0.5, rect.y0 + 0.5, rect.x1 - 0.5, rect.y1 - 0.5)
        if rect.is_valid and not rect.is_empty:
            data = fitz_page.get_text("dict", clip=rect)
            parts: List[str] = []
            for block in data.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    line_txt = "".join(
                        _fix_span_text(s.get("font", ""), s.get("text", ""))
                        for s in line.get("spans", [])
                    ).strip()
                    if line_txt:
                        parts.append(line_txt)
            joined = " ".join(parts)
            joined = re.sub(r"\s+", " ", joined).strip()
            if joined:
                return joined
    # Fallback to pdfplumber cell text with rupee normalization
    cleaned = re.sub(r"\s+", " ", (fallback_text or "")).strip()
    cleaned = re.sub(r"\bn(?=\d)", "₹", cleaned)
    return cleaned


def _extract_ordered_page_content(
    fitz_page: fitz.Page,
    plumber_page: pdfplumber.page.Page,
    page_number: int,
) -> PageRecord:
    """Extract text and tables in top-to-bottom reading order on a page."""
    raw_tables = plumber_page.find_tables()
    extracted_tables: List[ExtractedTable] = []
    table_items: List[Tuple[float, ExtractedTable]] = []
    table_bboxes: List[Tuple[float, float, float, float]] = []

    for tbl in raw_tables:
        raw_rows = tbl.extract()
        if not raw_rows or len(raw_rows) < 2:
            continue
        bbox = tbl.bbox
        table_bboxes.append(bbox)

        rows_cells = tbl.rows
        clean_rows: List[List[str]] = []
        for r_idx, raw_row in enumerate(raw_rows):
            row_cells_bbox = rows_cells[r_idx].cells if r_idx < len(rows_cells) else []
            parsed_row: List[str] = []
            for c_idx, cell_val in enumerate(raw_row):
                cell_bbox = row_cells_bbox[c_idx] if c_idx < len(row_cells_bbox) else None
                parsed_row.append(_extract_cell_text_with_fitz(fitz_page, cell_bbox, cell_val or ""))
            if any(parsed_row):
                clean_rows.append(parsed_row)

        if len(clean_rows) >= 2:
            et = ExtractedTable(
                page=page_number,
                headers=clean_rows[0],
                rows=clean_rows[1:],
                bbox=bbox,
            )
            extracted_tables.append(et)
            table_items.append((bbox[1], et))

    # Build top-to-bottom stream mixing non-table lines and structured table markers
    items: List[Tuple[float, str]] = []
    data = fitz_page.get_text("dict")
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            lbbox = line.get("bbox", (0, 0, 0, 0))
            if table_bboxes and _mostly_inside_any(lbbox, table_bboxes):
                continue
            spans_text = "".join(
                _fix_span_text(s.get("font", ""), s.get("text", ""))
                for s in line.get("spans", [])
            ).strip()
            if spans_text:
                items.append((lbbox[1], spans_text))

    for y_top, et in table_items:
        table_block = (
            f"\n[[TABLE_START page={page_number}]]\n"
            f"{et.to_row_sentences()}\n"
            f"[[TABLE_END]]\n"
        )
        items.append((y_top, table_block))

    items.sort(key=lambda pair: pair[0])
    combined_text = "\n".join(text for _, text in items)

    return PageRecord(
        page=page_number,
        text=combined_text,
        tables=extracted_tables,
        table_bboxes=table_bboxes,
    )


def _parse_doc_metadata(first_page_text: str, filename: str) -> Dict[str, str]:
    """Parse official document header fields from page 1."""
    lines = [ln.strip() for ln in first_page_text.splitlines() if ln.strip()]
    cat_info = DOCUMENT_CATEGORIES.get(
        filename,
        {
            "category": "general",
            "label": "General Financial Policy",
            "short_title": filename,
        },
    )

    title_parts: List[str] = []
    for ln in lines[:4]:
        if re.match(r"^(Document Code|Effective Date|Issuing Authority|Classification|Table of Contents)", ln, re.I):
            break
        title_parts.append(ln)
    title = " ".join(title_parts).strip() or cat_info["short_title"]

    def _find(pattern: str) -> str:
        m = re.search(pattern, first_page_text, re.I)
        return m.group(1).strip() if m else ""

    return {
        "title": title,
        "document_code": _find(r"Document Code:\s*(.+)"),
        "effective_date": _find(r"Effective Date:\s*(.+)"),
        "issuing_authority": _find(r"Issuing Authority:\s*(.+)"),
        "classification": _find(r"Classification:\s*(.+)"),
        "category": cat_info["category"],
        "category_label": cat_info["label"],
    }


def load_pdf(file_path: Path | str) -> DocumentRecord:
    """Load a single PDF into a structured DocumentRecord."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    file_hash = compute_file_hash(path)
    pages: List[PageRecord] = []

    with fitz.open(path) as fitz_doc, pdfplumber.open(path) as plumber_doc:
        total_pages = len(fitz_doc)
        for idx in range(total_pages):
            page_record = _extract_ordered_page_content(
                fitz_page=fitz_doc[idx],
                plumber_page=plumber_doc.pages[idx],
                page_number=idx + 1,
            )
            pages.append(page_record)

    meta = _parse_doc_metadata(pages[0].text if pages else "", path.name)
    return DocumentRecord(
        source=path.name,
        file_path=str(path),
        file_hash=file_hash,
        title=meta["title"],
        document_code=meta["document_code"],
        effective_date=meta["effective_date"],
        issuing_authority=meta["issuing_authority"],
        classification=meta["classification"],
        category=meta["category"],
        category_label=meta["category_label"],
        total_pages=len(pages),
        pages=pages,
    )


def load_all_pdfs(data_dir: Path | str) -> List[DocumentRecord]:
    """Load all PDF documents from the configured data directory in sorted order."""
    directory = Path(data_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Data directory not found: {directory}")

    pdf_files = sorted(directory.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {directory}")

    return [load_pdf(pdf_file) for pdf_file in pdf_files]
