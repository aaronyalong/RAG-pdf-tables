"""PDF ingestion: extract text and tables with pdfplumber and turn them into chunks.

The tables in the source PDF have no ruled borders, so they are located from the
layout instead: a table row is a line with a text label followed by numeric cells.
All pages are read as one stream of lines, so a table that crosses a page break
stays in one piece.
"""
import logging
import re
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from statistics import median

import pdfplumber
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pdfplumber.utils import cluster_objects

from rag import config

logging.getLogger("pdfminer").setLevel(logging.ERROR)  # font warning from Chrome-generated PDFs

CELL_GAP = 8     # points: a wider horizontal gap separates two cells
INDENT = 20      # points: row labels start at most this far from the left margin
NUMERIC = re.compile(r"^[\d.,%()$\-–— ]+(pts)?$")


def is_numeric(text):
    return bool(NUMERIC.match(text)) and (any(ch.isdigit() for ch in text) or text in "-–—")


@dataclass
class Cell:
    text: str
    x0: float
    x1: float

    @property
    def center(self):
        return (self.x0 + self.x1) / 2


@dataclass
class Line:
    page: int
    cells: list
    gap: float | None  # vertical distance to the previous line on the page (None at page top)
    size: float
    bold: bool

    @property
    def text(self):
        return " ".join(c.text for c in self.cells)

    @property
    def x0(self):
        return self.cells[0].x0

    @property
    def x1(self):
        return self.cells[-1].x1

    @property
    def is_data(self):
        """A table row: a text label followed only by numeric cells."""
        first, *rest = self.cells
        return bool(rest) and not is_numeric(first.text) and all(is_numeric(c.text) for c in rest)

    @property
    def new_block(self):
        """True when a blank gap separates this line from the previous one."""
        return self.gap is not None and self.gap > self.size


@dataclass
class Row:
    label: str
    values: list
    page: int
    new_block: bool


@dataclass
class Table:
    number: int
    title: str
    section: str
    columns: list  # header of the label column, then one header per value column
    rows: list


@dataclass
class Paragraph:
    section: str
    page: int
    text: str


# lines

def read_lines(pdf_path, pages=None, drop_lines=()):
    """Read the PDF as one list of lines; each line is split into cells at wide gaps."""
    lines = []
    with pdfplumber.open(pdf_path) as pdf:
        first, last = pages or (1, len(pdf.pages))
        for page in pdf.pages[first - 1:last]:
            words = page.extract_words(extra_attrs=["fontname", "size"])
            prev_bottom = None
            for group in cluster_objects(words, itemgetter("top"), tolerance=3):
                group.sort(key=itemgetter("x0"))
                gap = None if prev_bottom is None else min(w["top"] for w in group) - prev_bottom
                prev_bottom = max(w["bottom"] for w in group)
                line = Line(page.page_number, to_cells(group), gap, group[0]["size"],
                            all("Bold" in w["fontname"] for w in group))
                if re.search(r"\w", line.text) and not any(re.search(p, line.text) for p in drop_lines):
                    lines.append(line)
    return lines


def to_cells(words):
    """Join words into cells. A lone "$" is attached to the number that follows it."""
    cells, dollar = [], False
    for i, w in enumerate(words):
        nxt = words[i + 1]["text"] if i + 1 < len(words) else ""
        if w["text"] == "$" and is_numeric(nxt):
            dollar = True
            continue
        text, dollar = ("$" if dollar else "") + w["text"], False
        if cells and w["x0"] - cells[-1].x1 <= CELL_GAP:
            cells[-1].text += " " + text
            cells[-1].x1 = w["x1"]
        else:
            cells.append(Cell(text, w["x0"], w["x1"]))
    for c in cells:
        if is_numeric(c.text):
            c.text = c.text.replace(" %", "%")
    return cells


# tables

def find_tables(lines):
    """Locate tables. Returns (caption, header, body) lists of line indexes per table."""
    left = min(ln.x0 for ln in lines)
    center = (left + max(ln.x1 for ln in lines)) / 2

    def is_caption(ln):  # a single line centred on the page, e.g. a statement title
        return len(ln.cells) == 1 and ln.x0 > left + INDENT and abs(ln.cells[0].center - center) <= 8

    def is_label(ln, value_left):  # a row with a label but no values, e.g. "Operating expenses"
        return (len(ln.cells) == 1 and ln.x0 <= left + INDENT and ln.x1 < value_left
                and (ln.gap is None or ln.gap < 2.5 * ln.size))

    found, i, floor = [], 0, 0
    while i < len(lines):
        if not lines[i].is_data:
            i += 1
            continue
        # Body: data rows, plus label-only rows that are followed by more data rows.
        body, pending = [i], []
        value_left = min(c.x0 for c in lines[i].cells[1:])
        for j in range(i + 1, len(lines)):
            ln = lines[j]
            if ln.is_data:
                body += pending + [j]
                pending = []
                value_left = min(value_left, *(c.x0 for c in ln.cells[1:]))
            elif is_label(ln, value_left):
                pending.append(j)
            else:
                break
        # Label-only rows may also sit between the header and the first data row.
        k, lead = i - 1, []
        while k >= floor and is_label(lines[k], value_left):
            lead.insert(0, k)
            k -= 1
        # Header: lines above the body with several cells, or one cell above the value columns.
        header, caption = [], []
        while k >= floor and len(header) < 4:
            ln = lines[k]
            if len(ln.cells) >= 2 or (ln.x0 > left + INDENT and not is_caption(ln)):
                header.insert(0, k)
                k -= 1
            else:
                break
        if header:
            body = lead + body
        else:
            k = i - 1
        while k >= floor and len(caption) < 5 and is_caption(lines[k]):
            caption.insert(0, k)
            k -= 1
        found.append((caption, header, body))
        i = floor = body[-1] + 1
    return found


def build_table(number, lines, caption, header, body):
    """Turn the located lines into rows and column headers."""
    data = [lines[i] for i in body if lines[i].is_data]

    # Cells of one column overlap horizontally; cells of different columns do not.
    spans = []
    for c in sorted((c for ln in data for c in ln.cells[1:]), key=lambda c: c.x0):
        if spans and c.x0 <= spans[-1][1] + 1:
            spans[-1][1] = max(spans[-1][1], c.x1)
        else:
            spans.append([c.x0, c.x1])
    right = [hi for _, hi in spans]
    n = len(right)

    def column_of(cell):
        return min(range(n), key=lambda j: abs(cell.x1 - right[j]))

    rows = []
    for i in body:
        ln = lines[i]
        values = [""] * n
        for c in ln.cells[1:]:
            values[column_of(c)] = c.text
        label = ln.cells[0].text
        if rows and label[:1].islower() and not any(rows[-1].values):
            rows[-1].label += " " + label  # a label that wrapped onto a second line
            rows[-1].values = values
        else:
            rows.append(Row(label, values, ln.page, ln.new_block))

    # Column headers: every column takes the nearest cell of each header line,
    # which also resolves headers that span several columns.
    pitch = median(b - a for a, b in zip(right, right[1:])) if n > 1 else 0
    anchors = [r - pitch / 2 for r in right]
    label_edge = right[0] - pitch if n > 1 else spans[0][0]
    columns = [[] for _ in range(n + 1)]
    for i in header:
        over_values = []
        for c in lines[i].cells:
            (columns[0] if c.center < label_edge else over_values).append(c)
        for j in range(n):
            if not over_values:
                break
            nearest = min(over_values, key=lambda c: abs(c.center - anchors[j]))
            if n == 1 or abs(nearest.center - anchors[j]) <= 1.6 * pitch:
                columns[j + 1].append(nearest)
    columns = [" ".join(c.text for c in col) for col in columns]

    caption_text = " ".join(lines[i].text for i in caption)
    return Table(number, caption_text, "", columns, rows)


def to_markdown(columns, rows):
    out = ["| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns)]
    out += ["| " + " | ".join([r.label, *r.values]) + " |" for r in rows]
    return "\n".join(out)


# extraction

def extract_pdf(pdf_path, pages=None, drop_lines=()):
    """Return (paragraphs, tables). Table lines are removed from the running text."""
    lines = read_lines(pdf_path, pages, drop_lines)
    if not lines:
        return [], []
    left = min(ln.x0 for ln in lines)
    located = {}
    for caption, header, body in find_tables(lines):
        located[min(caption + header + body)] = (caption, header, body)

    paragraphs, tables, skip = [], [], set()
    section, open_para = Path(pdf_path).stem, False
    for i, ln in enumerate(lines):
        if i in located:
            caption, header, body = located[i]
            table = build_table(len(tables) + 1, lines, caption, header, body)
            titles = [lines[k].text for k in caption if lines[k].bold]
            if titles and len(max(titles, key=len).split()) >= 3:
                section = max(titles, key=len)  # a titled statement is its own section
            elif table.title:
                table.title = f"{section} - {table.title}"
            elif paragraphs and paragraphs[-1].text.endswith(":"):
                table.title = paragraphs[-1].text  # the sentence that introduces the table
            table.title = table.title or section
            table.section = section
            tables.append(table)
            skip.update(caption + header + body)
            open_para = False
        if i in skip:
            continue
        if ln.bold and len(ln.cells) == 1 and ln.x0 <= left + 2 and len(ln.text) < 100:
            section, open_para = ln.text, False  # heading
            continue
        ends_sentence = paragraphs and paragraphs[-1].text.endswith((".", ":", "!", "?", "”", '"'))
        same = open_para and (not ends_sentence if ln.gap is None else not ln.new_block)
        if same:
            paragraphs[-1].text += " " + ln.text
        else:
            paragraphs.append(Paragraph(section, ln.page, ln.text))
            open_para = True
    return paragraphs, tables


# chunking

def split_rows(table, max_chars):
    """Split a long table into row groups, breaking at blank-line gaps where possible."""
    blocks = []
    for row in table.rows:
        if row.new_block or not blocks:
            blocks.append([])
        blocks[-1].append(row)

    def size(rows):
        return len(to_markdown(table.columns, rows))

    parts = [[]]
    for block in blocks:
        if parts[-1] and size(parts[-1] + block) > max_chars:
            parts.append([])
        for row in block:
            if parts[-1] and size(parts[-1] + [row]) > max_chars:
                parts.append([])  # a single block that is still too long
            parts[-1].append(row)
    return parts


def build_chunks(paragraphs, tables, source):
    """Text is split per section; every table (or table part) is one chunk."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP, add_start_index=True)
    chunks = []

    for s, (section, group) in enumerate(groupby(paragraphs, key=lambda p: p.section), 1):
        group = list(group)
        text = "\n\n".join(p.text for p in group)
        starts, pos = [], 0
        for p in group:
            starts.append((pos, p.page))
            pos += len(p.text) + 2
        for n, doc in enumerate(splitter.create_documents([text]), 1):
            page = max((st for st in starts if st[0] <= doc.metadata["start_index"]), default=starts[0])[1]
            chunks.append(Document(
                page_content=f"{section}\n\n{doc.page_content}",
                metadata={"chunk_id": f"text-{s:02d}-{n:02d}", "page": page, "section": section,
                          "chunk_type": "text", "table_id": "", "source": source}))

    for t in tables:
        parts = split_rows(t, config.MAX_TABLE_CHARS)
        for n, rows in enumerate(parts, 1):
            many = len(parts) > 1
            head = f"Table {t.number}: {t.title}" + (f" (part {n} of {len(parts)})" if many else "")
            chunks.append(Document(
                page_content=f"{head}\nSection: {t.section}\n\n{to_markdown(t.columns, rows)}",
                metadata={"chunk_id": f"table-{t.number}" + (f"-{n}" if many else ""), "page": rows[0].page,
                          "section": t.section, "chunk_type": "table", "table_id": f"T{t.number}",
                          "source": source}))
    return chunks


def ingest_pdf(pdf_path, pages=None, drop_lines=()):
    """PDF file -> list of chunk Documents."""
    paragraphs, tables = extract_pdf(pdf_path, pages, drop_lines)
    return build_chunks(paragraphs, tables, Path(pdf_path).name)
