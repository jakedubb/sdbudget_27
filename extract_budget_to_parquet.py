#!/usr/bin/env python3
"""Extract comparative budget tables from pb_full.pdf into parquet."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Iterable

import fitz
import pandas as pd


VALUE_TOKEN_RE = re.compile(r"^\(?\$?-?[\d,]+(?:\.\d+)?%?\)?\$?$|^-$")
FY_TOKEN_RE = re.compile(r"FY\s*20(25|26|27)|FY20(25|26|27)", re.IGNORECASE)
OCR_ZERO_TOKENS = {"so", "s0"}
STOP_TABLE_RE = re.compile(
    r"\b("
    r"Budget Adjustments?|Description|Mission|Key Performance|Performance Indicator|"
    r"Definition|Baseline|Goals?|Activities?|Do the adjustments|YES|NO|Budget Equity|"
    r"Appendix|Guide to the Budget"
    r")\b",
    re.IGNORECASE,
)
HEADER_SIGNAL_RE = re.compile(
    r"\b("
    r"FY|Actual|Actuals|Adopted|Draft|Budget|Change|Total|Job|Personnel|"
    r"Non-Personnel|Revenue|Revenues|Expenditures|Department|Category|Categories|"
    r"Fringe|Fund|Funds|FTE|Wages"
    r")\b",
    re.IGNORECASE,
)
TITLE_PREFERENCE_RE = re.compile(
    r"\b("
    r"Summary|Revenue|Revenues|Expenditures|Personnel|Category|Categories|"
    r"Fringe|Department|Fund|Funds|FTE|NON-PERSONNEL|PERSONNEL"
    r")\b",
    re.IGNORECASE,
)
GROUP_LINE_RE = re.compile(
    r"^(General Fund|Special Revenue Funds|Capital Project Funds|Enterprise Funds|"
    r"Internal Service Funds|Other Funds|.* Fund|.* Funds)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Word:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str

    @property
    def center_x(self) -> float:
        return (self.x0 + self.x1) / 2


@dataclass
class Line:
    y: float
    words: list[Word]

    @property
    def text(self) -> str:
        return " ".join(word.text for word in sorted(self.words, key=lambda w: w.x0)).strip()

    @property
    def upper(self) -> str:
        return self.text.upper()


def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def is_value_token(token: str) -> bool:
    if token.lower() in OCR_ZERO_TOKENS:
        return True
    if token == "$":
        return False
    if token in {"2025", "2026", "2027"}:
        return False
    return bool(VALUE_TOKEN_RE.fullmatch(token))


def numeric_value_count(line: Line) -> int:
    return sum(1 for word in line.words if is_value_token(word.text))


def is_data_line(line: Line) -> bool:
    return numeric_value_count(line) >= 2


def is_footer(line: Line) -> bool:
    text = normalize_spaces(line.text)
    if not text:
        return True
    upper = text.upper()
    if "CITY OF SAN DIEGO" in upper or "FISCAL YEAR 2027" in upper:
        return True
    if text in {"DRAFT BUDGET", "VOLUME 1", "VOLUME 2", "VOLUME 3"}:
        return True
    if re.fullmatch(r"-?\s*\d+\s*-?", text):
        return True
    return False


def has_header_signal(line: Line) -> bool:
    return bool(HEADER_SIGNAL_RE.search(line.text))


def has_years(text: str, years: Iterable[str]) -> bool:
    return all(re.search(rf"FY\s*{year}|FY{year}", text, re.IGNORECASE) for year in years)


def extract_lines(page: fitz.Page, y_tol: float = 1.2) -> list[Line]:
    raw_words = page.get_text("words", sort=True)
    words = [
        Word(x0, y0, x1, y1, text.strip())
        for x0, y0, x1, y1, text, *_ in raw_words
        if text and text.strip()
    ]
    lines: list[Line] = []
    for word in words:
        cy = (word.y0 + word.y1) / 2
        if lines and abs(cy - lines[-1].y) <= y_tol:
            lines[-1].words.append(word)
            lines[-1].y = (lines[-1].y + cy) / 2
        else:
            lines.append(Line(y=cy, words=[word]))
    for line in lines:
        line.words.sort(key=lambda w: w.x0)
        line.words = merge_numeric_fragments(line.words)
    return lines


def merge_numeric_fragments(words: list[Word]) -> list[Word]:
    merged: list[Word] = []
    idx = 0
    while idx < len(words):
        current = words[idx]
        x0, y0, x1, y1, text = current.x0, current.y0, current.x1, current.y1, current.text
        next_idx = idx + 1
        while next_idx < len(words):
            nxt = words[next_idx]
            gap = nxt.x0 - x1
            if gap > 32:
                break
            if text in {"$", "($", "$(", "("}:
                text += nxt.text
            elif nxt.text.startswith((",", ".")) or nxt.text == "%":
                text += nxt.text
            else:
                break
            x1 = nxt.x1
            y0 = min(y0, nxt.y0)
            y1 = max(y1, nxt.y1)
            next_idx += 1
        merged.append(Word(x0=x0, y0=y0, x1=x1, y1=y1, text=text))
        idx = next_idx
    return merged


def toc_contexts(pdf: fitz.Document) -> dict[int, str]:
    entries = pdf.get_toc(simple=True)
    cleaned: list[tuple[int, str, int]] = []
    for level, title, page_number in entries:
        cleaned_title = clean_toc_title(title)
        if cleaned_title:
            cleaned.append((level, cleaned_title, page_number))
    cleaned.sort(key=lambda item: (item[2], item[0]))

    page_context: dict[int, str] = {}
    stack: list[tuple[int, str]] = []
    idx = 0
    for page_number in range(1, pdf.page_count + 1):
        while idx < len(cleaned) and cleaned[idx][2] <= page_number:
            level, title, _ = cleaned[idx]
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            idx += 1
        page_context[page_number] = " > ".join(title for _, title in stack)
    return page_context


def clean_toc_title(title: str) -> str | None:
    title = normalize_spaces(title)
    if not title:
        return None

    stem = Path(title).stem
    lower = stem.lower()

    manual = {
        "pb_full": None,
        "volume i v3": "Volume I",
        "v2_full": "Volume II",
        "pb_v3 (002)": "Volume III",
        "pb_v2guidetothebudget": "Guide to the Budget",
        "pb_v2capitalout": "Capital Outlay",
        "pb_v2cityattorney": "City Attorney",
        "city attorney_pvr": "City Attorney",
        "pb_v2cityauditor": "City Auditor",
        "pb_v2cityclerk": "City Clerk",
        "city clerk_pvr": "City Clerk",
        "pb_v2citycouncil": "City Council",
        "pb_v2planning": "City Planning",
        "city planning_pvr": "City Planning",
        "pb_v2citytreasurer": "City Treasurer",
        "city treasurer_pvr_1": "City Treasurer",
        "pb_v2citywide": "Citywide Program Expenditures",
        "pb_v2communications": "Communications",
        "communications_pvr report": "Communications",
        "pb_v2comp": "Compliance",
        "compliance_pvr": "Compliance",
        "pb_v2conventioncenter": "Convention Center",
        "pb_v2dof": "Department of Finance",
        "department of finance_pvr": "Department of Finance",
        "pb_v2deptofit": "Department of Information Technology",
        "department of information technology_pvr": "Department of Information Technology",
        "pb_v2dsd": "Development Services",
        "development services department_pvr": "Development Services",
        "pb_v2econdev": "Economic Development",
        "economic development_pvr": "Economic Development",
        "pb_v2ecp": "Engineering and Capital Projects",
        "engineering and capital projects_pvr": "Engineering and Capital Projects",
        "pb_v2esd": "Environmental Services",
        "pb_v2ethicscommission": "Ethics Commission",
        "pb_v2firelifeguard": "Fire and Lifeguard Facilities",
        "pb_v2firerescue": "Fire-Rescue",
        "pb_v2gastax": "Gas Tax Fund",
        "pb_v2genservices": "General Services",
        "general services_pvr": "General Services",
        "pb_v2hssd": "Homelessness Strategies and Solutions",
        "homelessness services_pvr": "Homelessness Strategies and Solutions",
        "pb_v2hr": "Human Resources",
        "human_resources_pvr": "Human Resources",
        "pb_v2library": "Library",
        "pb_v2lrpm": "Long Range Property Management",
        "pb_v2lmihf": "Low/Moderate Income Housing Fund",
        "pb_v2missionbayparkimprovement": "Mission Bay Park Improvements Fund",
        "pb_v2mbbpimprovements": "San Diego Regional Parks Improvement Fund",
        "pb_v2copp": "Commission on Police Practices",
        "pb_v2iba": "Office of the IBA",
        "pb_v2mayor": "Office of the Mayor",
        "office of the mayor_pvr": "Office of the Mayor",
        "pb_v2parkandrec": "Parks & Recreation",
        "parks & recreation_pvr": "Parks & Recreation",
        "pb_v2panda": "Performance and Analytics",
        "pb_v2personnel": "Personnel",
        "pb_v2police": "Police",
        "pb_v2psanddebtservices": "Public Services and Debt Services",
        "pb_v2publicutilities": "Public Utilities",
        "pb_v2purchasing": "Purchasing and Contracting",
        "pb_v2riskmgmt": "Risk Management",
        "risk management_pvr report": "Risk Management",
        "pb_v2regionalparks": "Regional Parks Improvement Fund",
        "pb_v2specialpromo": "Special Promotional Programs",
        "pb_v2stormwater": "Stormwater",
        "stormwater_pvr": "Stormwater",
        "pb_v2tran": "Transportation",
        "pb_v2tot": "TOT Homelessness",
        "pb_v2transnet": "TransNet",
        "pb_v2transportation": "Transportation",
        "transportation_pvr": "Transportation",
        "pb_v2zooexhibits": "Zoological Exhibits Maintenance Fund",
    }
    if lower in manual:
        return manual[lower]

    if title.endswith(".pdf"):
        return None

    return title


def extract_page_subject(lines: list[Line], page_height: float) -> str | None:
    candidates: list[tuple[int, float, str]] = []
    for line in lines:
        text = normalize_spaces(line.text)
        if not text or is_footer(line):
            continue
        if FY_TOKEN_RE.search(text) or numeric_value_count(line):
            continue
        if len(line.words) > 6:
            continue
        if text in {"Financial Summary and Schedules"}:
            continue
        if line.y < 40:
            candidates.append((0, line.y, text))
        elif line.y > page_height - 90:
            candidates.append((1, line.y, text))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]


def collect_header_candidate(lines: list[Line], start: int) -> tuple[list[Line], int]:
    candidate: list[Line] = []
    saw_year = False
    idx = start
    while idx < len(lines) and len(candidate) < 4:
        line = lines[idx]
        if is_footer(line):
            break
        if candidate and line.y - candidate[-1].y > 26:
            break
        if is_data_line(line):
            break
        if has_header_signal(line) or (saw_year and len(line.words) <= 4):
            candidate.append(line)
            if FY_TOKEN_RE.search(line.text):
                saw_year = True
            idx += 1
            continue
        break
    return candidate, idx


def infer_expected_columns(candidate_lines: list[Line]) -> tuple[list[str], str]:
    combined = normalize_spaces(" ".join(line.text for line in candidate_lines))
    upper = combined.upper()

    columns: list[str] = []
    if re.search(r"FY\s*2025|FY2025", combined, re.IGNORECASE):
        columns.append("fy2025")
    if re.search(r"FY\s*2026|FY2026", combined, re.IGNORECASE):
        columns.append("fy2026")
    if re.search(r"FY\s*2027|FY2027", combined, re.IGNORECASE):
        columns.append("fy2027")
    if "CHANGE" in upper:
        columns.append("change")
    if "TOTAL" in upper and ("JOB" in upper or "WAGES" in upper):
        columns.append("total")

    kind = "job" if ("JOB NUMBER" in upper or "WAGES" in upper) else "comparison"
    return columns, kind


def candidate_is_valid(candidate_lines: list[Line], lines: list[Line], end_idx: int) -> bool:
    if not candidate_lines:
        return False
    combined = normalize_spaces(" ".join(line.text for line in candidate_lines))
    columns, _ = infer_expected_columns(candidate_lines)
    if "fy2027" not in columns:
        return False
    if "fy2026" not in columns and "fy2025" not in columns:
        return False

    next_idx = end_idx
    while next_idx < len(lines) and is_footer(lines[next_idx]):
        next_idx += 1
    if next_idx >= len(lines):
        return False
    next_line = lines[next_idx]
    if not (numeric_value_count(next_line) or GROUP_LINE_RE.match(normalize_spaces(next_line.text))):
        return False
    return True


def infer_table_name(
    candidate_lines: list[Line],
    outline_path: str | None,
    page_subject: str | None,
) -> str:
    standalone: list[str] = []
    prefixes: list[str] = []
    for line in candidate_lines:
        text = normalize_spaces(line.text)
        if not text:
            continue
        if not FY_TOKEN_RE.search(text) and not is_data_line(line):
            standalone.append(text)
        fy_match = FY_TOKEN_RE.search(text)
        if fy_match:
            prefix = normalize_spaces(text[: fy_match.start()])
            if prefix:
                prefixes.append(prefix)

    preferred = [text for text in standalone if TITLE_PREFERENCE_RE.search(text)]
    if preferred:
        return preferred[-1]
    if prefixes:
        return prefixes[-1]
    if standalone:
        return standalone[-1]
    if page_subject:
        return page_subject
    if outline_path:
        return outline_path.split(" > ")[-1]
    return "Budget Table"


def select_value_words(line: Line, expected_count: int) -> list[Word]:
    candidates = [word for word in line.words if is_value_token(word.text)]
    if not candidates:
        return []
    candidates.sort(key=lambda word: word.x1)
    return candidates[-expected_count:]


def infer_column_anchors(
    lines: list[Line],
    start_idx: int,
    expected_columns: list[str],
) -> dict[str, float]:
    sample_positions: list[list[float]] = []
    idx = start_idx
    while idx < len(lines) and len(sample_positions) < 8:
        line = lines[idx]
        if is_footer(line):
            idx += 1
            continue
        candidate, end = collect_header_candidate(lines, idx)
        if idx != start_idx and candidate_is_valid(candidate, lines, end):
            break
        if STOP_TABLE_RE.search(line.text):
            break
        values = select_value_words(line, len(expected_columns))
        if len(values) == len(expected_columns):
            sample_positions.append([word.x1 for word in values])
        elif sample_positions and not numeric_value_count(line):
            break
        idx += 1

    if not sample_positions:
        raise ValueError("Could not infer column anchors from sample rows.")

    return {
        column: float(median(position_list))
        for column, position_list in zip(
            expected_columns,
            zip(*sample_positions, strict=True),
        )
    }


def assign_values(
    value_words: list[Word],
    expected_columns: list[str],
    anchors: dict[str, float],
) -> dict[str, str | None]:
    if not value_words:
        return {column: None for column in expected_columns}

    ordered_columns = expected_columns
    anchor_values = [anchors[column] for column in ordered_columns]
    boundaries = [
        (anchor_values[idx] + anchor_values[idx + 1]) / 2
        for idx in range(len(anchor_values) - 1)
    ]
    assigned: dict[str, str | None] = {column: None for column in ordered_columns}

    for word in sorted(value_words, key=lambda item: item.x1):
        idx = 0
        while idx < len(boundaries) and word.x1 > boundaries[idx]:
            idx += 1
        while idx < len(ordered_columns) and assigned[ordered_columns[idx]] is not None:
            idx += 1
        if idx >= len(ordered_columns):
            for fallback in reversed(range(len(ordered_columns))):
                if assigned[ordered_columns[fallback]] is None:
                    idx = fallback
                    break
            else:
                continue
        assigned[ordered_columns[idx]] = word.text
    return assigned


def looks_like_job_code(text: str) -> bool:
    return bool(re.fullmatch(r"\d{6,8}", text))


def parse_numeric(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip()
    if text.lower() in OCR_ZERO_TOKENS:
        return 0.0
    if not text or text == "-":
        return None
    negative = text.startswith("(") and text.endswith(")")
    text = text.strip("()")
    text = text.replace("$", "").replace(",", "").replace("%", "")
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return -value if negative else value


def classify_units(
    table_name: str,
    item: str | None,
    table_kind: str,
) -> tuple[str | None, str | None]:
    joined = f"{table_name} {item or ''}".lower()
    if table_kind == "job":
        return "fte", "currency"
    if "%" in joined:
        return "percent", "percent"
    if "fte" in joined or "position" in joined or "personnel" in joined and "department personnel" in table_name.lower():
        return "fte", "fte"
    return "currency", "currency"


def classify_row_type(item: str | None, table_kind: str) -> str:
    if not item:
        return "detail"
    upper = item.upper()
    if "SUBTOTAL" in upper:
        return "subtotal"
    if upper == "TOTAL" or upper.endswith(" TOTAL") or upper.startswith("TOTAL "):
        return "total"
    if table_kind == "job":
        return "job"
    return "detail"


def parse_table_rows(
    lines: list[Line],
    start_idx: int,
    expected_columns: list[str],
    table_name: str,
    table_kind: str,
    base_record: dict[str, object],
) -> tuple[list[dict[str, object]], int]:
    anchors = infer_column_anchors(lines, start_idx, expected_columns)
    rows: list[dict[str, object]] = []
    idx = start_idx
    current_group: str | None = None

    while idx < len(lines):
        line = lines[idx]
        if is_footer(line):
            idx += 1
            continue

        candidate, end = collect_header_candidate(lines, idx)
        if idx != start_idx and candidate_is_valid(candidate, lines, end):
            break
        if STOP_TABLE_RE.search(line.text):
            break

        value_words = select_value_words(line, len(expected_columns))
        if not value_words:
            text = normalize_spaces(line.text)
            if GROUP_LINE_RE.match(text):
                current_group = text
                idx += 1
                continue
            if len(line.words) > 4:
                break
            idx += 1
            continue

        values = assign_values(value_words, expected_columns, anchors)
        selected_ids = {(word.x0, word.y0, word.x1, word.y1, word.text) for word in value_words}
        label_tokens = [
            word.text
            for word in line.words
            if (word.x0, word.y0, word.x1, word.y1, word.text) not in selected_ids and word.text != "$"
        ]
        raw_label = normalize_spaces(" ".join(label_tokens))
        item_code = None
        item = raw_label or None
        if table_kind == "job" and raw_label:
            parts = raw_label.split()
            if parts and looks_like_job_code(parts[0]):
                item_code = parts[0]
                item = normalize_spaces(" ".join(parts[1:])) or None

        fy_unit, total_unit = classify_units(table_name, item or raw_label, table_kind)
        row = {
            **base_record,
            "table_name": table_name,
            "table_kind": table_kind,
            "group_name": current_group,
            "row_type": classify_row_type(item or raw_label, table_kind),
            "item_code": item_code,
            "item": item,
            "raw_item_label": raw_label or None,
            "fy2025": parse_numeric(values.get("fy2025")),
            "fy2026": parse_numeric(values.get("fy2026")),
            "fy2027": parse_numeric(values.get("fy2027")),
            "change": parse_numeric(values.get("change")),
            "total": parse_numeric(values.get("total")),
            "fy_unit": fy_unit,
            "total_unit": total_unit,
            "raw_row_text": normalize_spaces(line.text),
        }
        rows.append(row)
        idx += 1

    return rows, idx


def extract_budget_rows(pdf_path: Path) -> pd.DataFrame:
    pdf = fitz.open(pdf_path)
    contexts = toc_contexts(pdf)
    extracted_rows: list[dict[str, object]] = []

    for page_number in range(1, pdf.page_count + 1):
        page = pdf[page_number - 1]
        lines = extract_lines(page)
        if not lines:
            continue
        page_subject = extract_page_subject(lines, page.rect.height)
        outline_path = contexts.get(page_number)
        base_record = {
            "source_pdf": pdf_path.name,
            "page_number": page_number,
            "outline_path": outline_path,
            "page_subject": page_subject,
        }

        idx = 0
        while idx < len(lines):
            if is_footer(lines[idx]):
                idx += 1
                continue
            candidate, end = collect_header_candidate(lines, idx)
            if not candidate or not candidate_is_valid(candidate, lines, end):
                idx += 1
                continue

            expected_columns, table_kind = infer_expected_columns(candidate)
            table_name = infer_table_name(candidate, outline_path, page_subject)
            try:
                rows, next_idx = parse_table_rows(
                    lines=lines,
                    start_idx=end,
                    expected_columns=expected_columns,
                    table_name=table_name,
                    table_kind=table_kind,
                    base_record=base_record,
                )
            except ValueError:
                idx = end
                continue
            extracted_rows.extend(rows)
            idx = max(next_idx, end)

    if not extracted_rows:
        raise ValueError("No comparative budget rows were extracted.")

    frame = pd.DataFrame(extracted_rows)
    column_order = [
        "source_pdf",
        "page_number",
        "outline_path",
        "page_subject",
        "table_name",
        "table_kind",
        "group_name",
        "row_type",
        "item_code",
        "item",
        "raw_item_label",
        "fy2025",
        "fy2026",
        "fy2027",
        "change",
        "total",
        "fy_unit",
        "total_unit",
        "raw_row_text",
    ]
    return frame[column_order]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_pdf", nargs="?", default="pb_full.pdf")
    parser.add_argument("output_parquet", nargs="?", default="budget_data.parquet")
    args = parser.parse_args()

    pdf_path = Path(args.input_pdf)
    output_path = Path(args.output_parquet)

    frame = extract_budget_rows(pdf_path)
    frame.to_parquet(output_path, index=False)

    print(f"wrote {len(frame):,} rows to {output_path}")
    print(frame.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
