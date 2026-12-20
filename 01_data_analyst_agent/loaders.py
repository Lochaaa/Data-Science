"""Read the files a person uploads into clean DataFrames.

Handles what real-world files throw at you: Excel workbooks with several sheets,
notes or documentation at the top of a CSV (lines starting with #), ; or tab
separators, and odd encodings. Each table comes back with a note saying what was
done to read it, so nothing happens silently.

It also looks for columns that could join two tables (same name, or an `id`
column whose values overlap), because a folder of files is usually one dataset
split across tables.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from scan import load_csv


@dataclass
class Table:
    name: str
    df: pd.DataFrame
    source: str
    notes: list[str] = field(default_factory=list)


def _strip_note_lines(data: bytes) -> tuple[bytes, int]:
    lines = data.splitlines(keepends=True)
    skip = 0
    while skip < len(lines) and (lines[skip].lstrip().startswith(b"#") or not lines[skip].strip()):
        skip += 1
    return b"".join(lines[skip:]), skip


def _decode_csv(data: bytes) -> tuple[pd.DataFrame, list[str]]:
    """Try the plain read first, then progressively more forgiving ones."""
    notes: list[str] = []
    body, skipped = _strip_note_lines(data)
    if skipped:
        notes.append(f"skipped {skipped} note lines at the top")
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        for sep, label in ((",", None), (";", "semicolon"), ("\t", "tab"), ("|", "pipe")):
            try:
                df = pd.read_csv(io.BytesIO(body), sep=sep, encoding=enc, low_memory=False)
            except (pd.errors.ParserError, UnicodeDecodeError, ValueError, pd.errors.EmptyDataError):
                continue
            if df.shape[1] > 1 and len(df):
                if label:
                    notes.append(f"read as {label}-separated")
                if enc == "latin-1":
                    notes.append("read with latin-1 encoding")
                return df, notes
    raise ValueError("Couldn't read this file as a table. Check that it has a header row and one row per line.")


def _parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Same date detection the agent uses (scan.load_csv), applied to an in-memory frame."""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return load_csv(buf)


def read_upload(filename: str, data: bytes) -> list[Table]:
    """One uploaded file -> one Table per CSV, or per non-empty sheet of an Excel workbook."""
    stem, ext = Path(filename).stem, Path(filename).suffix.lower()
    if ext in (".xlsx", ".xlsm", ".xls"):
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
        tables = []
        for sheet, df in sheets.items():
            df = df.dropna(how="all").dropna(axis=1, how="all")
            if df.shape[1] < 2 or df.empty:
                continue
            name = stem if len(sheets) == 1 else f"{stem}:{sheet}"
            tables.append(Table(name, _parse_dates(df), filename, [f"sheet '{sheet}'"]))
        if not tables:
            raise ValueError("No sheet in this workbook has a table with at least two columns.")
        return tables
    if ext == ".parquet":
        return [Table(stem, pd.read_parquet(io.BytesIO(data)), filename)]
    df, notes = _decode_csv(data)
    return [Table(stem, _parse_dates(df), filename, notes)]


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# --------------------------------------------------------------------------- #
# Join keys between tables
# --------------------------------------------------------------------------- #
def _key_like(name: str) -> bool:
    return bool(re.search(r"(^id$|_id$|^id_|key$|code$|^sku$)", name.lower()))


def find_join_keys(tables: list[Table], min_overlap: float = 0.5) -> list[dict]:
    """Pairs of tables that share a column whose values overlap. Overlap is the share of the
    smaller table's distinct values found in the other table."""
    out = []
    for i, a in enumerate(tables):
        for b in tables[i + 1:]:
            pair = []
            for col in sorted(set(a.df.columns) & set(b.df.columns)):
                va, vb = set(a.df[col].dropna().astype(str)), set(b.df[col].dropna().astype(str))
                if not va or not vb:
                    continue
                overlap = len(va & vb) / min(len(va), len(vb))
                if overlap < min_overlap:
                    continue
                ua, ub = a.df[col].is_unique, b.df[col].is_unique
                kind = "one-to-one" if ua and ub else "one-to-many" if ua or ub else "many-to-many"
                score = overlap + (0.5 if _key_like(col) else 0) + (0.3 if (ua or ub) else 0)
                if kind == "many-to-many" and not _key_like(col):
                    continue  # shared attributes like 'region' aren't join keys
                pair.append({"left": a.name, "right": b.name, "column": col, "overlap": round(overlap, 3),
                             "relationship": kind, "score": round(score, 2)})
            shared = set(a.df.columns) & set(b.df.columns)
            if pair and len(shared) >= 3 and len(shared) >= min(a.df.shape[1], b.df.shape[1]) - 1:
                continue  # one table was built from the other (e.g. an enriched copy): nothing to join
            if pair:
                out.append(max(pair, key=lambda r: r["score"]))  # best key per pair of tables
    return sorted(out, key=lambda r: -r["score"])


def merge_tables(left: pd.DataFrame, right: pd.DataFrame, on: str, how: str = "left",
                 suffix: str = "_right") -> pd.DataFrame:
    return left.merge(right, on=on, how=how, suffixes=("", suffix))
