"""Text cleaning, structural parsing, and metadata-preserving deduplication.

Important FinBase dataset characteristics addressed here:
1. Removes noisy Table of Contents markdown anchor lines (`[Section X...](#section-x)`).
2. Strips literal `**` markdown markers leaked by PDF generation.
3. Fixes extracted spacing typos (e.g. `Authenticationmandatory` -> `Authentication mandatory`)
   while strictly preserving ₹ amounts, percentages, GST figures, TATs, and clause codes.
4. Collapses exact/template-identical repeated sections (Sections 6-20 / 4-20) and cyclic
   FAQ clones (Q001-Q100 repeating 10 unique templates) ONLY when normalized content matches
   100% — preserving all merged section numbers and policy clause codes in metadata.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from app.services.document_loader import DocumentRecord


@dataclass
class StructuredSection:
    """A cleaned, traceable logical block (policy section, subsection, or FAQ item)."""

    source: str
    document_title: str
    document_code: str
    effective_date: str
    category: str
    category_label: str
    page: int
    end_page: int
    section_heading: str
    text: str
    block_type: str  # "policy_section" | "faq" | "metadata_header"
    policy_ref: str = ""
    merged_refs: str = ""
    duplicate_count: int = 1


@dataclass
class PreprocessingStats:
    """Telemetry describing cleaning and deduplication impact."""

    source: str
    raw_sections: int = 0
    kept_sections: int = 0
    collapsed_sections: int = 0
    raw_faqs: int = 0
    kept_faqs: int = 0
    collapsed_faqs: int = 0
    rupee_symbols_preserved: int = 0
    tables_extracted: int = 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "source": self.source,
            "raw_sections": self.raw_sections,
            "kept_sections": self.kept_sections,
            "collapsed_sections": self.collapsed_sections,
            "raw_faqs": self.raw_faqs,
            "kept_faqs": self.kept_faqs,
            "collapsed_faqs": self.collapsed_faqs,
            "rupee_symbols_preserved": self.rupee_symbols_preserved,
            "tables_extracted": self.tables_extracted,
        }


_TOC_LINE_RE = re.compile(r"^[•\-\*]?\s*\[.*?\]\(#.*?\)\s*$")
_SECTION_HEADER_RE = re.compile(r"^Section\s+(\d+(?:\.\d+)?)\s*:\s*(.+)$", re.I)
_SUBSECTION_HEADER_RE = re.compile(r"^(\d+\.\d+)\s+([A-Z].+)$")
_FAQ_HEADER_RE = re.compile(r"^(Q\d{3})\s*:\s*(.+)$")
_CLAUSE_CODE_RE = re.compile(r"Clause\s+([A-Z]{2,5}-[A-Z]{2,5}-\d{3,4})", re.I)
_STD_CODE_RE = re.compile(r"\b(FB-[A-Z]+-\d{3})\b")


def clean_line(line: str) -> str:
    """Clean a single line while preserving all financial values and symbols."""
    # Remove literal markdown bold/italic markers leaked in PDF text
    line = line.replace("**", "")
    # Fix known missing-space PDF extraction artifact
    line = line.replace("Authenticationmandatory", "Authentication mandatory")
    # Normalize non-breaking spaces and repeated inline whitespace
    line = line.replace("\u00a0", " ")
    # Ensure space after bullet marker
    line = re.sub(r"^•([^\s])", r"• \1", line)
    # Normalize multiple spaces
    line = re.sub(r"[ \t]{2,}", " ", line).strip()
    return line


def _join_wrapped_lines(raw_lines: List[str]) -> str:
    """Rejoin PDF-wrapped prose lines while keeping headings, bullets, and tables intact."""
    output: List[str] = []
    in_table = False

    for raw in raw_lines:
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("[[TABLE_START"):
            in_table = True
            output.append("\n[Structured Table]")
            continue
        if stripped == "[[TABLE_END]]":
            in_table = False
            output.append("")
            continue

        line = clean_line(stripped)
        if not line:
            continue

        if in_table:
            output.append(line)
            continue

        is_structural = (
            line.startswith("•")
            or line.startswith("- ")
            or bool(re.match(r"^\d+[\.\)]\s+", line))
            or bool(_SECTION_HEADER_RE.match(line))
            or bool(_SUBSECTION_HEADER_RE.match(line))
            or bool(_FAQ_HEADER_RE.match(line))
            or line.startswith("Document Code:")
            or line.startswith("Effective Date:")
        )

        if not output or is_structural or output[-1] == "" or output[-1].startswith("[Structured Table]"):
            output.append(line)
        else:
            prev = output[-1]
            # Join line if previous line did not end cleanly with terminal punctuation
            if not re.search(r"[.!?:;]$", prev) and len(prev) > 0:
                if prev.endswith("-") and len(prev) > 1 and prev[-2].isalpha() and line[0].islower():
                    output[-1] = prev[:-1] + line
                else:
                    output[-1] = prev + " " + line
            else:
                output.append(line)

    text = "\n".join(output)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def _normalize_for_template_hash(text: str, heading: str = "") -> str:
    """Normalize purely incremental IDs so exact template clones hash identically.

    Crucial guarantee: Financial amounts (₹1,000, 3%, 18% GST, 24 months, U69) are NOT
    stripped, so any policy with a different rate, limit, condition, or fee gets a
    completely different hash and is always retained!
    """
    combined = f"{heading}\n{text}"
    # Remove trailing FAQ numbering tags like "(Operational case 1)" or "(Wealth product query 12)"
    combined = re.sub(r"\([A-Za-z ]+\s+\d+\)", "", combined)
    # Remove incremental FAQ ID Q001..Q100
    combined = re.sub(r"\bQ\d{3}\b", "Q#", combined)
    # Remove incremental clause/standard suffixes like FB-OPS-007, PL-REG-001, PL-VAL-0001
    combined = re.sub(r"\bFB-[A-Z]+-\d{2,4}\b", "FB-STD-#", combined)
    combined = re.sub(r"\b[A-Z]{2,5}-[A-Z]{2,5}-\d{3,4}\b", "CLAUSE-#", combined)
    # Remove section number prefixes inside headings & guideline/clause numbers (e.g. "Guideline 6.4:")
    combined = re.sub(r"\bSection\s+\d+\s*:", "Section #:", combined, flags=re.I)
    combined = re.sub(r"\b(Guideline|Clause|Rule|Item|Standard|Protocol)\s+\d+\.\d+", r"\1 #.#", combined, flags=re.I)
    combined = re.sub(r"\bStandards?\s+\d+\b", "Standards #", combined, flags=re.I)
    combined = re.sub(r"\s+", " ", combined).strip().lower()
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


def _format_number_ranges(nums: List[int]) -> str:
    """Format sorted integers as compact ranges, e.g. [6,7,8,9,10] -> '6-10'."""
    if not nums:
        return ""
    sorted_nums = sorted(set(nums))
    ranges: List[str] = []
    start = prev = sorted_nums[0]
    for n in sorted_nums[1:]:
        if n == prev + 1:
            prev = n
        else:
            ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = n
    ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ", ".join(ranges)


def _split_document_into_blocks(doc: DocumentRecord) -> Tuple[List[StructuredSection], int]:
    """Parse all pages of a DocumentRecord into logical sections and FAQ entries."""
    # Flatten lines with their page numbers while dropping TOC noise
    tagged_lines: List[Tuple[int, str]] = []
    in_toc = False
    tables_count = 0

    for page_rec in doc.pages:
        tables_count += len(page_rec.tables)
        for line in page_rec.text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if re.match(r"^Table of Contents$", stripped, re.I):
                in_toc = True
                continue
            if in_toc:
                if _TOC_LINE_RE.match(stripped):
                    continue
                if _SECTION_HEADER_RE.match(stripped):
                    in_toc = False
                elif stripped.startswith("•") and "](" in stripped:
                    continue
                else:
                    in_toc = False
            # Drop stray TOC link lines anywhere
            if _TOC_LINE_RE.match(stripped):
                continue
            tagged_lines.append((page_rec.page, stripped))

    blocks: List[StructuredSection] = []
    current_heading = f"Overview — {doc.title}"
    current_type = "policy_section"
    current_start_page = 1
    current_end_page = 1
    current_lines: List[str] = []
    parent_section_title = ""
    in_faq_directory = False

    def _flush() -> None:
        nonlocal current_lines
        if not current_lines:
            return
        body = _join_wrapped_lines(current_lines)
        current_lines = []
        if not body or len(body) < 15:
            return
        # Extract policy reference code if present
        clause_m = _CLAUSE_CODE_RE.search(body)
        std_m = _STD_CODE_RE.search(body)
        policy_ref = clause_m.group(1) if clause_m else (std_m.group(1) if std_m else "")

        blocks.append(
            StructuredSection(
                source=doc.source,
                document_title=doc.title,
                document_code=doc.document_code,
                effective_date=doc.effective_date,
                category=doc.category,
                category_label=doc.category_label,
                page=current_start_page,
                end_page=current_end_page,
                section_heading=current_heading,
                text=body,
                block_type=current_type,
                policy_ref=policy_ref,
            )
        )

    for page_num, line in tagged_lines:
        sec_m = _SECTION_HEADER_RE.match(line)
        faq_m = _FAQ_HEADER_RE.match(line)

        if sec_m and not line.lower().startswith("section 6."):
            _flush()
            sec_id, sec_title = sec_m.group(1), sec_m.group(2).strip()
            heading = f"Section {sec_id}: {sec_title}"
            current_heading = heading
            parent_section_title = heading
            current_type = "policy_section"
            current_start_page = page_num
            current_end_page = page_num
            in_faq_directory = "faq directory" in sec_title.lower()
            continue

        # Handle "Section 6.1: ..." style nested headers (as seen in sample_5.pdf)
        if sec_m and line.lower().startswith("section 6."):
            _flush()
            sec_id, sec_title = sec_m.group(1), sec_m.group(2).strip()
            current_heading = f"Section {sec_id}: {sec_title}"
            current_type = "policy_section"
            current_start_page = page_num
            current_end_page = page_num
            continue

        if faq_m:
            _flush()
            faq_id = faq_m.group(1)
            q_text = clean_line(faq_m.group(2))
            current_heading = f"{parent_section_title} — {faq_id}" if parent_section_title else f"FAQ {faq_id}"
            current_type = "faq"
            current_start_page = page_num
            current_end_page = page_num
            current_lines = [f"{faq_id}: {q_text}"]
            continue

        # Treat numbered subsections (e.g., "4.2 Upfront Processing Charges") as dedicated blocks
        sub_m = _SUBSECTION_HEADER_RE.match(line)
        if sub_m and not in_faq_directory and len(line) < 90:
            _flush()
            current_heading = f"{parent_section_title} — {line}" if parent_section_title else line
            current_type = "policy_section"
            current_start_page = page_num
            current_end_page = page_num
            continue

        # Ignore top-level document metadata lines repeated into overview block
        if current_heading.startswith("Overview") and re.match(
            r"^(Document Code:|Effective Date:|Issuing Authority:|Classification:)",
            line,
            re.I,
        ):
            current_lines.append(line)
            current_end_page = page_num
            continue

        current_lines.append(line)
        current_end_page = page_num

    _flush()
    return blocks, tables_count


def _deduplicate_blocks(blocks: List[StructuredSection]) -> Tuple[List[StructuredSection], Dict[str, int]]:
    """Collapse exact/template-identical sections & FAQs while keeping all reference IDs."""
    kept: List[StructuredSection] = []
    seen_map: Dict[str, Tuple[int, List[int], List[str]]] = {}
    counts = {"collapsed_sections": 0, "collapsed_faqs": 0}

    for block in blocks:
        # Don't merge blocks containing unique headings unless body template is truly identical
        sig = _normalize_for_template_hash(block.text, block.section_heading)

        # Extract numeric identifier for compact range reporting
        num_match = (
            re.search(r"Q(\d{3})", block.section_heading)
            if block.block_type == "faq"
            else re.search(r"Section\s+(\d+):", block.section_heading)
        )
        num_val = int(num_match.group(1)) if num_match else None

        if sig in seen_map:
            kept_idx, nums, refs = seen_map[sig]
            if num_val is not None:
                nums.append(num_val)
            if block.policy_ref and block.policy_ref not in refs:
                refs.append(block.policy_ref)
            kept[kept_idx].duplicate_count += 1
            if block.block_type == "faq":
                counts["collapsed_faqs"] += 1
            else:
                counts["collapsed_sections"] += 1
        else:
            nums = [num_val] if num_val is not None else []
            refs = [block.policy_ref] if block.policy_ref else []
            seen_map[sig] = (len(kept), nums, refs)
            kept.append(block)

    # Annotate canonical blocks with their merged reference ranges
    for idx, nums, refs in seen_map.values():
        blk = kept[idx]
        if blk.duplicate_count > 1:
            if blk.block_type == "faq":
                id_str = ", ".join(f"Q{n:03d}" for n in sorted(set(nums)))
                ref_note = f" (also {refs[0]}..{refs[-1]})" if len(refs) > 1 else ""
                blk.merged_refs = f"Merged equivalent FAQ entries: {id_str}{ref_note}"
            else:
                sec_range = _format_number_ranges(nums)
                ref_note = f"; Standards {refs[0]}..{refs[-1]}" if len(refs) > 1 else ""
                blk.merged_refs = f"Applies equivalently across Sections {sec_range}{ref_note}"
        else:
            blk.merged_refs = blk.policy_ref

    return kept, counts


def preprocess_document(
    doc: DocumentRecord,
    dedup: bool = True,
) -> Tuple[List[StructuredSection], PreprocessingStats]:
    """Clean, parse, and optionally deduplicate a single DocumentRecord."""
    raw_blocks, tables_count = _split_document_into_blocks(doc)
    raw_sections = sum(1 for b in raw_blocks if b.block_type != "faq")
    raw_faqs = sum(1 for b in raw_blocks if b.block_type == "faq")

    if dedup:
        final_blocks, counts = _deduplicate_blocks(raw_blocks)
    else:
        final_blocks = raw_blocks
        counts = {"collapsed_sections": 0, "collapsed_faqs": 0}

    rupee_count = sum(b.text.count("₹") for b in final_blocks)
    stats = PreprocessingStats(
        source=doc.source,
        raw_sections=raw_sections,
        kept_sections=sum(1 for b in final_blocks if b.block_type != "faq"),
        collapsed_sections=counts["collapsed_sections"],
        raw_faqs=raw_faqs,
        kept_faqs=sum(1 for b in final_blocks if b.block_type == "faq"),
        collapsed_faqs=counts["collapsed_faqs"],
        rupee_symbols_preserved=rupee_count,
        tables_extracted=tables_count,
    )
    return final_blocks, stats


def preprocess_all_documents(
    docs: List[DocumentRecord],
    dedup: bool = True,
) -> Tuple[List[StructuredSection], List[PreprocessingStats]]:
    """Preprocess all loaded PDF documents and return blocks + per-document stats."""
    all_blocks: List[StructuredSection] = []
    all_stats: List[PreprocessingStats] = []
    for doc in docs:
        blocks, stats = preprocess_document(doc, dedup=dedup)
        all_blocks.extend(blocks)
        all_stats.append(stats)
    return all_blocks, all_stats
