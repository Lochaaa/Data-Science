"""Autonomous Data Analyst Agent.

Give it a CSV. It profiles the data, runs a quick statistical scan for leads, plans an analysis, writes and runs pandas
code cell by cell (fixing its own errors), hunts for anomalies, writes a report,
and then FACT-CHECKS its own report by recomputing every specific claim with code
and re-running it. The share of specific claims that the data contradicts is the
run's claim error rate (a measured hallucination rate).

    python agent.py data.csv
    python agent.py data.csv --goal "Why did revenue drop in Q3?" --questions 6
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import textwrap
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from kernel import Kernel
from llm import LLM
from scan import load_csv, scan_leads

SYSTEM = ("You are a careful senior data analyst. You only state facts you have computed. "
          "You write short, correct pandas code. You always answer in the JSON format requested.")


# --------------------------------------------------------------------------- #
# Tracing: every step goes to trace.jsonl so a run can be audited afterwards.
# --------------------------------------------------------------------------- #
class Tracer:
    def __init__(self, run_dir: Path):
        self.path = run_dir / "trace.jsonl"
        self.t0 = time.time()

    def log(self, kind: str, **data):
        rec = {"t": round(time.time() - self.t0, 2), "kind": kind, **data}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        print(f"[{rec['t']:>7.1f}s] {kind}: " + textwrap.shorten(
            json.dumps(data, ensure_ascii=False, default=str), 140))


def profile_dataframe(df: pd.DataFrame, max_cols: int = 40) -> str:
    """Deterministic data profile: no LLM, so the agent starts from facts."""
    lines = [f"Shape: {df.shape[0]} rows x {df.shape[1]} columns", "", "Columns:"]
    for col in df.columns[:max_cols]:
        s = df[col]
        info = f"- {col!r}: dtype={s.dtype}, nulls={int(s.isna().sum())}, unique={s.nunique(dropna=True)}"
        if pd.api.types.is_datetime64_any_dtype(s):
            info += f" (already parsed as datetime), from {s.min().date()} to {s.max().date()}"
        elif pd.api.types.is_numeric_dtype(s):
            info += f", min={s.min():.4g}, median={s.median():.4g}, max={s.max():.4g}"
        else:
            top = s.astype(str).value_counts().head(3).index.tolist()
            info += f", examples={top}"
        lines.append(info)
    lines += ["", "First 5 rows:", df.head().to_string(max_colwidth=30)]
    return "\n".join(lines)


def clean_code(code: str) -> str:
    """Models sometimes double-escape newlines inside JSON, giving one line full of
    literal backslash-n sequences, or drop the newlines altogether so several statements
    run together on one line. Put the line breaks back."""
    code = str(code or "").strip()
    if "\n" not in code and "\\n" in code:
        code = code.replace("\\n", "\n").replace("\\t", "    ")
    try:
        ast.parse(code)
        return code
    except SyntaxError:
        pass
    fixed = "\n".join(split_statements(line) for line in code.split("\n"))
    try:
        ast.parse(fixed)
        return fixed
    except SyntaxError:
        return code


_STMT_START = re.compile(r"(?:print|plt\.\w+|display)\(|(?:import|from|for|if|with|del|assert)\b|"
                         r"[A-Za-z_][\w.]*(?:\[[^\]]*\])?\s*(?:[-+*/]?=)(?!=)")


def split_statements(line: str) -> str:
    """Break a line where a new statement starts at bracket depth 0, outside strings:
    'x = f(a) print(x)' -> 'x = f(a)\nprint(x)'. Lines that already parse are left alone."""
    try:
        ast.parse(line.strip())
        return line
    except SyntaxError:
        pass
    indent = line[: len(line) - len(line.lstrip())]
    out, depth, quote, i, start = [], 0, None, 0, 0
    while i < len(line):
        ch = line[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == " " and depth == 0 and i > start and line[start:i].strip() and _STMT_START.match(line, i + 1):
            prev = line[start:i].rstrip()
            if prev and prev[-1] not in ",(+-*/=<>&|%:\\" and not prev.endswith((" and", " or", " not", " in", " if", " else")):
                out.append(prev.strip())
                start = i + 1
        i += 1
    out.append(line[start:].strip())
    return "\n".join(indent + part for part in out if part)


HELPERS = ("robust_z", "spearman", "per_day")
HELPER_IMPORT = "from helpers import robust_z, spearman, per_day"


def drop_helper_overrides(code: str) -> str:
    """The model likes to write its own robust_z, and its versions were wrong in two real runs.
    Remove top-level defs, assignments and imports that rebind a helper name; the real
    helpers are imported again before every cell anyway."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    lines = code.split("\n")
    drop = set()
    for node in tree.body:
        names = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.module == "helpers":
                names = ["helpers"]
            else:
                names = [(a.asname or a.name).split(".")[0] for a in node.names]
                if any(n in HELPERS for n in names) and len(names) > 1:
                    continue  # mixed import: leave it, the reload below wins
        elif isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if names and all(n in HELPERS or n == "helpers" for n in names):
            start = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
            drop.update(range(start - 1, node.end_lineno))
    if not drop:
        return code
    return "\n".join(line for i, line in enumerate(lines) if i not in drop)


def diagnose(output: str) -> str:
    """Turn common errors into a specific instruction for the retry."""
    m = re.search(r"No module named '([\w.]+)'", output)
    if m:
        return (f"The module '{m.group(1)}' is NOT installed and cannot be installed. "
                "Use only pandas, numpy and matplotlib. (Robust z-score: (x - x.median()) / (1.4826 * (x - x.median()).abs().median()))")
    m = re.search(r"cannot import name '(\w+)' from '([\w.]+)'", output)
    if m:
        return (f"'{m.group(1)}' does not exist in {m.group(2)}. Don't import helpers that may not exist. "
                "Use the ready-made helpers robust_z(series) and spearman(a, b), or plain pandas methods.")
    m = re.search(r"object has no attribute '(\w+)'", output)
    if m:
        hint = (" Series.mad() was removed from pandas; use robust_z(series) instead."
                if m.group(1) == "mad" else "")
        return f"'{m.group(1)}' is not a method of that object.{hint} Use only standard pandas/numpy methods."
    if output.startswith("EmptyDaysSkipped"):
        return ("Use per_day(sub['date'], start, end) for an average per day, with the start and end of the period "
                "you mean: it counts days with no rows as 0.")
    if output.startswith("DisagreesWithScan"):
        return ("Check your filter first: print how many rows it keeps. Measure exactly the pattern in the scan lead, "
                "in the same segment, and print that number. For extreme values: ext = df[robust_z(df[col]).abs() > 8] "
                "(the whole column, never .apply), then the share is (ext[group] == value).mean() * 100, "
                "divided by the extreme rows and not by all rows.")
    if output.startswith("NaNResult"):
        return ("Your result is NaN, almost certainly because a column has missing values. Drop them first "
                "(e.g. sub = df[['a', 'b']].dropna()), or use spearman(a, b), which drops them for you.")
    if "SyntaxError" in output:
        return ("Python couldn't parse your code. Put every statement on its own line (a real newline, \\n in "
                "the JSON string), and check brackets and quotes.")
    if "unexpected character after line continuation" in output:
        return "Your code contained a literal backslash-n. Put each statement on its own real line."
    if "KeyError" in output:
        return "A column name is wrong. Use only the exact column names from the profile."
    return "Read the error and change the code."


def _normalise(code: str) -> str:
    """Code with whitespace and semicolons removed, to spot a 'new' attempt that is the old one reformatted."""
    return re.sub(r"[\s;]+", "", code or "")


def _only_nan(output: str) -> bool:
    """True when the cell printed nan and no real number at all."""
    return bool(re.search(r"\bnan\b", output, re.I)) and not re.search(r"\d", output)


def _to_number(x):
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    m = re.search(r"-?[\d,]*\.?\d+(?:e[+-]?\d+)?", str(x).replace("Rs", "").replace("₹", ""), re.I)
    if not m:
        return None
    try:
        return float(m.group().replace(",", ""))
    except ValueError:
        return None


_PER_PERIOD = re.compile(r"\.dt\.(?:date\b|normalize\(|floor\(|to_period\()")
_CALENDAR_PART = re.compile(r"\.dt\.(?:year|quarter|month|month_name|day|dayofweek|day_of_week|weekday|day_name|hour)\b")
_FILLED = re.compile(r"\b(?:per_day|reindex|resample|asfreq|date_range)\(")


def skips_empty_days(code: str, date_cols: list[str]) -> bool:
    """True when code averages counts or totals per day (or week) of a filtered table without
    filling the empty days: groupby and value_counts only return days that have rows, so an
    outage looks mild. The full table (`df`) is exempt: a day missing from all data isn't a zero."""
    if not date_cols:
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    dates = "|".join(re.escape(c) for c in date_cols)
    by_date = re.compile(rf"groupby\((?:by=)?\[?[^()]*'(?:{dates})'|\['(?:{dates})'\]\.(?:value_counts|nunique)\(")
    whole = re.compile(rf"df(?:\.groupby\((?:by=)?(?:'(?:{dates})'|df\['(?:{dates})'\][^,\[\]]*)\)|\['(?:{dates})'\])")

    def periodic(node, methods) -> bool:
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in methods):
            return False
        src = ast.unparse(node)
        per_period = _PER_PERIOD.search(src) or (by_date.search(src) and not _CALENDAR_PART.search(src))
        return bool(per_period and not _FILLED.search(src) and not whole.match(src))

    totals = ("value_counts", "size", "count", "sum")
    counted: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            counted = counted | names if periodic(node.value, totals) else counted - names
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("mean", "median", "min")):
            base = node.func.value
            if periodic(base, totals) or (isinstance(base, ast.Name) and base.id in counted):
                return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and periodic(node.right, ("nunique",)):
            return True
    return False


def numbers_in(text: str) -> list[float]:
    return [float(x.replace(",", "")) for x in
            re.findall(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?:e[+-]?\d+)?(?!\w)", str(text), re.I)]


def agrees_with_lead(lead: dict, output: str) -> bool:
    """Does the output contain at least one of the values the scan measured? Shares may be
    printed as 99.3 or 0.993. Dates are removed first, so their digits can't match."""
    nums = numbers_in(re.sub(r"\d{4}-\d{2}(?:-\d{2})?", " ", output))
    for want in lead["values"]:
        tol = max(0.03 * abs(want), 0.006 if abs(want) < 1 else 0)
        if any(abs(x - want) <= tol for x in nums):
            return True
    shares = {"extreme": lead["values"][1:], "missing": lead["values"][:1],
              "volume": lead["values"][2:]}.get(lead["kind"], [])
    return any(want and abs(abs(x) * 100 - want) <= 0.03 * abs(want) for x in nums for want in shares) or (
        lead["kind"] == "volume" and any(abs(-x - lead["values"][3]) <= 0.03 * lead["values"][3] for x in nums))


def direction_errors(text: str, leads: list[dict]) -> list[dict]:
    """Sentences that state a scan lead the wrong way round, e.g. price outliers with "a lower
    median price". Only sentences naming the lead's column and segment are judged."""
    def plain(x):
        return str(x).lower().replace("_", " ")
    out = []
    # "weaker in Electronics, whereas it is stronger in Groceries" is two statements
    for sent in re.split(r"\n+|(?<=[.!?])\s+|;\s+|,?\s+(?:whereas|while|but)\s+", text):
        s = plain(sent)
        for lead in leads:
            cols = [plain(c) for c in (lead["column"] if isinstance(lead["column"], tuple) else (lead["column"],))]
            about = all(re.search(rf"\b{re.escape(plain(v))}\b", s) for v in lead["segment"].values())
            if lead["kind"] == "volume":
                about = about and re.search(r"order|volume", s)
            else:
                about = about and all(c in s for c in cols)
            if lead["kind"] == "extreme":
                about = about and re.search(r"extreme|outlier|robust sd", s) and "correlation" not in s
            elif lead["kind"] == "correlation":
                about = about and re.search(r"correlation|relationship|link|association", s)
            judged = s
            if lead["kind"] == "correlation":  # "higher discounts go with lower ratings" is about the columns
                judged = re.sub(rf"\b(?:higher|lower)\s+(?:{'|'.join(map(re.escape, cols))})", " ", s)
            m = re.search(lead["wrong"], judged) if about else None
            if m:
                out.append({"claim": sent.strip(" -*#"), "stated": m.group(), "actual": lead["measured"],
                            "check": "direction of the scan lead", "verdict": "refuted"})
                break
    return out


def _compare_yes_no(stated, actual: bool, expr: str) -> str:
    """A check that returned True or False. It only says something about the claim if it tests the
    value the claim states: 'a < b' being True doesn't confirm 'fell to 2.0'."""
    s = str(stated).strip().lower()
    if s in ("true", "yes", "false", "no"):
        return "verified" if (s in ("true", "yes")) == actual else "refuted"
    days = re.findall(r"\d{4}-\d{2}-\d{2}", s)
    n = _to_number(stated)
    if days:
        tested = all(d in expr for d in days)
    elif n is not None:
        tested = any(abs(x - v) < 1e-9 for x in numbers_in(expr) for v in (n, n / 100))
    else:
        tested = bool(s) and s in expr.lower()
    return ("verified" if actual else "refuted") if tested else "uncheckable"


def is_circular(stated, expr: str) -> bool:
    """A check that filters on the very name it should find: df[df.city == 'Pune']['city'].iloc[0]
    is 'Pune' whatever the data says."""
    if not isinstance(stated, str) or re.search(r"\d", stated) or not stated.strip():
        return False
    name = re.escape(stated.strip())
    return bool(re.search(rf"(?:==\s*|isin\(\[)['\"]{name}['\"]", expr, re.I))


def compare(stated, actual: str, expr: str = "") -> str:
    """verified / refuted / uncheckable. Numbers: 3% tolerance, and a stated '12%' matches 0.12.
    Names: case-insensitive containment either way. True/False: see _compare_yes_no."""
    if stated is None or actual is None:
        return "uncheckable"
    a_str = str(actual).strip("'\"")
    if a_str in ("True", "False"):
        return _compare_yes_no(stated, a_str == "True", expr)
    s_num, a_num = _to_number(stated), _to_number(a_str)
    looks_numeric = isinstance(stated, (int, float)) or bool(re.fullmatch(r"[\s₹Rs.,%\d+-]+", str(stated) or "x"))
    actual_numeric = a_num is not None and re.fullmatch(r"[\s\d.,eE+-]+", a_str) is not None
    if looks_numeric != bool(actual_numeric):
        return "uncheckable"  # a name compared with a number: the check itself is wrong
    if actual_numeric and s_num is not None:
        for cand in (a_num, a_num * 100, a_num / 100):
            # 3% relative tolerance; the absolute floor is tiny for small numbers, so a stated
            # share of 0.00013 is not "verified" by an actual 0.0
            if abs(cand - s_num) <= max(0.03 * abs(s_num), 0.005 if abs(s_num) >= 0.1 else 1e-5):
                return "verified"
        return "refuted"
    s_txt, a_txt = str(stated).lower().strip(), a_str.lower()
    if not s_txt or not a_txt or a_txt in {"nan", "none"}:
        return "uncheckable"
    return "verified" if (s_txt in a_txt or a_txt in s_txt) else "refuted"


_DOWN = re.compile(r"\b(drop|dropp|fell|fall|declin|decreas|down|lower|reduc|shrank|lost)", re.I)


def signed_change(c: dict, stated):
    """'fell 92.9%' is a change of -92.9: give a positive stated drop its sign."""
    if str(c.get("kind", "")).lower() != "change":
        return stated
    num = _to_number(stated)
    if num is not None and num > 0 and _DOWN.search(str(c.get("claim", ""))):
        return -num
    return stated


def claim_expression(c: dict, n_rows: int) -> str | None:
    """The expression that recomputes a claim's true value. Shares of a subset and changes
    between two numbers are built here from their parts, so the denominator can't be wrong
    (in real runs the model divided by all rows, or by the wrong period)."""
    kind = str(c.get("kind", "")).lower()
    if kind == "share" and c.get("rows") and c.get("part"):
        rows, part = f"({c['rows']})", f"({c['part']})"
        # a subset that is the whole table means the filter did nothing: the check would just
        # repeat the report's mistake, so it is refused rather than scored
        return (f"(lambda r, p: None if (r.sum() == 0 or r.sum() >= {n_rows}) "
                f"else round(float((r & p).sum()) / float(r.sum()) * 100, 2))"
                f"({rows}.fillna(False).astype(bool), {part}.fillna(False).astype(bool))")
    if kind == "change" and c.get("before") is not None and c.get("after") is not None:
        return (f"(lambda b, a: None if not b else round((a - b) / b * 100, 2))"
                f"(float({c['before']}), float({c['after']}))")
    expr = str(c.get("expression", "")).strip()
    return expr or None


class DataAnalystAgent:
    def __init__(self, csv_path: str, llm: LLM | None = None, goal: str | None = None,
                 n_questions: int = 7, max_attempts: int = 3, cell_timeout: int = 60,
                 out_dir: str = "runs"):
        self.csv_path = str(Path(csv_path).resolve())
        self.llm = llm or LLM()
        self.goal = goal or "Give a useful exploratory analysis: key patterns, drivers, segments and anomalies."
        self.n_questions = n_questions
        self.max_attempts = max_attempts
        self.run_dir = Path(out_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.chart_dir = self.run_dir / "charts"
        self.chart_dir.mkdir(parents=True, exist_ok=True)
        self.tracer = Tracer(self.run_dir)
        setup = textwrap.dedent(f"""
            import pandas as pd, numpy as np
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            pd.set_option("display.width", 160)
            pd.set_option("display.max_columns", 30)
            import sys
            sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
            from scan import load_csv
            CHART_DIR = {str(self.chart_dir.resolve())!r}
            df = load_csv({self.csv_path!r})  # date columns arrive as datetime64

            from helpers import robust_z, spearman, per_day
        """)
        self.kernel = Kernel(setup, timeout=cell_timeout)
        self.df = load_csv(self.csv_path)
        self.profile = profile_dataframe(self.df)
        self.date_cols = [c for c in self.df.columns if pd.api.types.is_datetime64_any_dtype(self.df[c])]
        self.scan = {lead["text"]: lead for lead in scan_leads(self.df)}
        self.signals = list(self.scan)
        self.findings: list[dict] = []
        self.leads: dict[str, str] = {}
        self.stats = {"cells_run": 0, "cell_errors": 0, "self_fixes": 0, "questions_failed": 0,
                      "answers_rejected": 0, "measured_by_scan": 0}

    # ---- 1. plan ----------------------------------------------------------
    def plan(self) -> list[str]:
        signal_text = "\n".join(f"{i}. {x}" for i, x in enumerate(self.signals, 1)) or "(none found)"
        n_general = max(2, self.n_questions - len(self.signals))
        prompt = f"""Dataset profile:
{self.profile}

Analysis goal: {self.goal}

An automated statistical scan flagged these CANDIDATE signals (unverified leads, may be noise):
{signal_text}

Write the analysis plan, each question answerable with one pandas cell:
- "signal_questions": EXACTLY one question per scan signal, in the same order ({len(self.signals)} total).
  Each must test whether that pattern is real and how big it is, naming the exact columns, segment
  values and dates, and comparing the segment to a sensible baseline (e.g. other cities, other weeks).
  The baseline must lie INSIDE the data's date range in the profile: never "the previous year" if the
  data doesn't contain it.
- "general_questions": exactly {n_general} more on overall patterns, drivers or trends.
Be specific. "Which city has the most revenue?" is fine; "How does revenue vary?" is too vague.

Reply as JSON: {{"signal_questions": ["...", ...], "general_questions": ["...", ...]}}"""
        out = self.llm.json(prompt, system=SYSTEM)
        sq = [q for q in out.get("signal_questions", []) if isinstance(q, str)][: len(self.signals)]
        gq = [q for q in out.get("general_questions", []) if isinstance(q, str)][:n_general]
        qs = sq + gq or [q for q in out.get("questions", []) if isinstance(q, str)][: self.n_questions]
        # Remember which scan lead each signal question tests, so the code and the report keep its direction.
        self.leads = dict(zip(sq, self.signals))
        self.tracer.log("plan", signals=self.signals, questions=qs)
        return qs

    # ---- 2. answer one question with code, self-repairing on errors ----------
    def answer(self, question: str, idx: int) -> dict | None:
        history, prev_code = "", ""
        lead = self.leads.get(question)
        scan = self.scan.get(lead)
        lead_text = (f"This question tests an automated scan lead: \"{lead}\"\n"
                     "Measure that exact pattern. Any baseline (other cities, other weeks) must come from dates "
                     "INSIDE the data's range shown in the profile; never compare with a period that has no data.\n"
                     if lead else "")
        for attempt in range(1, self.max_attempts + 1):
            prompt = f"""Dataset profile (the DataFrame is already loaded as `df`):
{self.profile}

Question: {question}
{lead_text}{history}
Write ONE Python cell that answers the question using pandas.
Rules:
- `df`, `pd`, `np`, `plt` and CHART_DIR already exist. Don't re-read the file.
- ONLY pandas, numpy and matplotlib are installed. No scipy, sklearn, statsmodels or seaborn.
- Ready-made helpers: robust_z(series) returns robust z-scores, so "more than 8 robust SDs from the median"
  is robust_z(df[col]).abs() > 8 (never compare raw values with robust_z);
  spearman(a, b) gives a rank correlation that ignores missing values;
  per_day(sub['date'], start, end) gives the average rows per calendar day and counts empty days as 0.
  Don't import other helpers, and don't define your own versions: use the ones provided.
- For an average per day or week of a SEGMENT use per_day: groupby and value_counts skip days with no rows,
  so their mean hides a drop to zero.
- Columns may contain missing values (NaN): drop them before correlations or numpy functions.
- "What share of X belongs to Y" means count(X and Y) / count(X), not divided by all rows.
- Date columns are ALREADY datetime64: use df['date'].dt.to_period('M'), .dt.month, etc. Don't re-parse.
- Don't use .resample() unless you first set_index on the date column.
- PRINT every number you will rely on, with a label (e.g. print("mean revenue:", x)).
- Keep printed output short (use .head(10), round numbers).
- If a chart truly helps, save it: plt.savefig(f"{{CHART_DIR}}/q{idx}.png", dpi=110, bbox_inches="tight"); plt.close()
- Put every statement on its own line.
- When combining conditions, wrap each one in parentheses: df[(a == 1) & ((b == 2) | (c == 3))].
  & binds tighter than |, so a | b & c silently filters the wrong rows.
- No file deletion, shell or network calls.

Reply as JSON: {{"thought": "one line plan", "code": "python code"}}"""
            out = self.llm.json(prompt, system=SYSTEM, temperature=0.2 if attempt == 1 else 0.6)
            code = drop_helper_overrides(clean_code(out.get("code", "")))
            if attempt > 1 and _normalise(code) == _normalise(prev_code):
                res = {"ok": False, "output": "RepeatedCode: identical to the attempt that already failed. Not run."}
            else:
                res = self.kernel.run(HELPER_IMPORT + "\n" + code)
            prev_code = code
            if res["ok"] and _only_nan(res["output"]):
                res = {"ok": False, "output": "NaNResult: every number printed was nan.\n" + res["output"]}
            self.stats["cells_run"] += 1
            self.tracer.log("cell", question=question, attempt=attempt, ok=res["ok"],
                            code=code, output=res["output"][:2000])
            rejected = None  # the code ran, but its answer can't be right
            if res["ok"] and res["output"].strip():
                if skips_empty_days(code, self.date_cols):
                    rejected = "EmptyDaysSkipped: the average only covers days that have rows; days with none were left out."
                elif scan and not agrees_with_lead(scan, res["output"]):
                    rejected = (f"DisagreesWithScan: none of your numbers match what the scan measured.\n"
                                f"Scan lead: {lead}\nYour output:\n{res['output'][:600]}")
                if not rejected:
                    if attempt > 1:
                        self.stats["self_fixes"] += 1
                    return self.summarise(question, code, res["output"], idx)
                self.stats["answers_rejected"] += 1
                self.tracer.log("answer_rejected", question=question, attempt=attempt, reason=rejected)
            else:
                self.stats["cell_errors"] += 1
            reason = rejected or (res["output"][-1500:] if not res["ok"] else "The cell printed nothing. Print the results.")
            history = (f"\nYour previous attempt #{attempt}:\n```python\n{code}\n```\nIt failed with:\n{reason}\n"
                       f"HOW TO FIX: {diagnose(reason)}\nWrite DIFFERENT code; repeating the same code will fail again.\n")
        if scan:
            # the scan already knows how to measure its own lead: use that rather than lose it, and say so
            res = self.kernel.run(HELPER_IMPORT + "\n" + scan["code"])
            if res["ok"]:
                self.stats["measured_by_scan"] += 1
                f = {"question": question, "lead": lead, "code": scan["code"], "output": res["output"],
                     "finding": scan["measured"], "interesting": True, "chart": None, "measured_by_scan": True}
                self.tracer.log("finding", question=question, finding=f["finding"], measured_by_scan=True)
                return f
        self.stats["questions_failed"] += 1
        self.tracer.log("gave_up", question=question)
        return None

    def summarise(self, question: str, code: str, output: str, idx: int) -> dict:
        prompt = f"""Question: {question}

Code that was run:
```python
{code}
```
Its exact output:
```
{output[:4000]}
```
State the finding in 1-3 sentences using ONLY numbers that appear in the output above.
If the output doesn't answer the question, say so.

Reply as JSON: {{"finding": "...", "interesting": true/false}}"""
        out = self.llm.json(prompt, system=SYSTEM)
        chart = self.chart_dir / f"q{idx}.png"
        f = {"question": question, "lead": self.leads.get(question), "code": code, "output": output, "finding": out.get("finding", ""),
             "interesting": bool(out.get("interesting", False)),
             "chart": f"charts/{chart.name}" if chart.exists() else None}
        self.tracer.log("finding", question=question, finding=f["finding"])
        return f

    # ---- 3. report --------------------------------------------------------
    def write_report(self) -> str:
        bullets = "\n".join(f"{i+1}. Q: {f['question']}\n"
                            + (f"   Scan lead it tested: {f['lead']}\n" if f.get("lead") else "")
                            + (f"   Measured directly: {self.scan[f['lead']]['measured']}\n"
                               if f.get("lead") in self.scan else "")
                            + f"   Finding: {f['finding']}"
                            for i, f in enumerate(self.findings))
        prompt = f"""You analysed a dataset. Goal: {self.goal}

Verified findings (computed by code):
{bullets}

Write a concise markdown report with sections:
## Executive summary (3-5 bullets)
## Key findings (one short paragraph per finding)
## Anomalies (one bullet for EVERY finding that tested a scan lead: name the exact segment, column,
   dates and size, say whether the data confirms the lead, and the direction: higher/lower, rise/drop)
## Caveats and next steps

Use ONLY numbers from the findings above. Do not invent figures. Don't drop a finding because it is
small or negative: a correlation of -0.25 vs -0.05 overall is a finding. Where a finding has a
"Measured directly" line, keep its direction (HIGHER/LOWER, STRONGER/WEAKER), and trust it if the finding disagrees. Prefer specific, checkable statements
("Pune App orders fell from X/week to Y/week in June") over vague ones ("revenue varies significantly").
Reply as JSON: {{"markdown": "..."}}"""
        md = self.llm.json(prompt, system=SYSTEM).get("markdown", "")
        self.tracer.log("report_written", chars=len(md))
        return md

    # ---- 4. fact-check the report against the data -------------------------
    def fact_check(self, report_md: str, max_claims: int = 12) -> list[dict]:
        """Extract SPECIFIC claims (a stated number or name), compute the true value with
        code, and compare in Python. Vague statements are never scored."""
        prompt = f"""Dataset profile (DataFrame `df`):
{self.profile}

Report:
{report_md}

Extract up to {max_claims} claims from the report that state a SPECIFIC number or a SPECIFIC name
(a city, category, date...). Include every such claim, especially in the Anomalies section: a report
usually has at least 5. Skip vague statements like "varies significantly" or "needs investigation".
For each claim give:
- "stated": the value the report states (a number like 1234.5, or a name like "Mumbai")
- "expression": ONE pandas expression (no assignments) on `df` that computes the TRUE value of that
  same quantity. It must return a single number or a single name, not a table. Use round(x, 2), not x.round(2).
  Return the value itself, never True/False. For an average per day use per_day(sub['date'], start, end):
  a groupby or value_counts mean leaves out days with no rows.
  The helpers robust_z(series) and spearman(a, b) are available. robust_z returns z-scores, so rows
  "more than 8 robust SDs from the median" are df[robust_z(df[col]).abs() > 8]; never compare raw values
  with robust_z. For "X% of those rows are in Y", divide within those rows, not by all of df.
  Example: claim "Mumbai has the highest total revenue" -> stated "Mumbai",
  expression df.groupby('city')['revenue'].sum().idxmax()
Two kinds of claim are checked in a fixed way instead of with "expression":
- A share of a SUBSET ("X% of extreme orders are Electronics"): give "kind": "share",
  "rows": a boolean mask on df for the subset, "part": a boolean mask for the part.
  The share is computed as count(rows & part) / count(rows) * 100.
  Example: "rows": "robust_z(df['revenue']).abs() > 8", "part": "df['category'] == 'Electronics'"
- A change between two periods or groups ("fell 92% from May to June"): give "kind": "change",
  "before" and "after": two expressions that each return one number. The change is (after - before) / before * 100.

Reply as JSON: {{"claims": [{{"claim": "...", "stated": ..., "expression": "..."}},
  {{"claim": "...", "stated": ..., "kind": "share", "rows": "...", "part": "..."}}]}}"""
        claims = self.llm.json(prompt, system=SYSTEM).get("claims", [])[:max_claims]
        results = []
        for c in claims:
            stated = c.get("stated")
            expr = claim_expression(c, len(self.df))
            if expr is None:
                results.append({"claim": c.get("claim", ""), "stated": stated, "actual": None,
                                "check": str(c.get("rows") or c.get("expression") or ""), "verdict": "uncheckable"})
                self.tracer.log("fact_check", claim=c.get("claim", ""), stated=stated, actual=None,
                                verdict="uncheckable")
                continue
            actual, verdict, problem = self._check(c, stated, expr)
            if problem:
                expr = self._repair_expression(c, expr, problem) or expr
                actual, verdict, _ = self._check(c, stated, expr)
            results.append({"claim": c.get("claim", ""), "stated": stated, "actual": actual,
                            "check": expr, "verdict": verdict})
            self.tracer.log("fact_check", claim=c.get("claim", ""), stated=stated, actual=actual, verdict=verdict,
                            check=expr)
        for r in direction_errors(report_md, list(self.scan.values())):
            results.append(r)
            self.tracer.log("fact_check", **r)
        return results

    def _check(self, c: dict, stated, expr: str):
        """(actual value, verdict, problem). A problem means the check itself is no good."""
        if skips_empty_days(expr, self.date_cols):
            return None, "uncheckable", ("The average leaves out days with no rows. "
                                         "Use per_day(sub['date'], start, end), which counts them as 0.")
        res = self._eval_claim(expr)
        if not (res["ok"] and "__VALUE__" in res["output"]):
            return None, "uncheckable", res["output"]
        actual = res["output"].split("__VALUE__", 1)[1].strip()
        if is_circular(stated, expr) and actual not in ("True", "False"):
            return actual, "uncheckable", (f"The check filters on {stated!r} and then finds {stated!r}, which proves "
                                           "nothing. Compute it from all groups, e.g. with groupby and idxmax.")
        verdict = compare(signed_change(c, stated), actual, expr)
        if actual in ("True", "False") and verdict == "uncheckable":
            return actual, verdict, "It returned True/False without testing the stated value. Return the value itself."
        return actual, verdict, None

    def _eval_claim(self, expr: str) -> dict:
        return self.kernel.run(f"{HELPER_IMPORT}\n__v = ({expr})\nprint('__VALUE__', repr(__v.item() if hasattr(__v, 'item') else __v))")

    def _repair_expression(self, claim: dict, expr: str, error: str) -> str | None:
        """One retry for a check expression that crashed: a broken check makes a claim uncheckable."""
        prompt = f"""This pandas expression was meant to compute the true value for the claim
"{claim.get('claim', '')}" but it failed:
{expr}
Error:
{error[-800:]}
Dataset profile (DataFrame `df`):
{self.profile}
Write ONE corrected pandas expression (no assignments) returning a single number or name.
Reply as JSON: {{"expression": "..."}}"""
        try:
            return str(self.llm.json(prompt, system=SYSTEM).get("expression", "")).strip() or None
        except Exception:
            return None

    # ---- run everything ---------------------------------------------------
    def run(self) -> Path:
        self.tracer.log("start", csv=self.csv_path, goal=self.goal, model=self.llm.model)
        try:
            for i, q in enumerate(self.plan(), start=1):
                f = self.answer(q, i)
                if f:
                    self.findings.append(f)
            report = self.write_report() if self.findings else "_No findings: every question failed._"
            checks = self.fact_check(report) if self.findings else []
        finally:
            self.kernel.close()

        n_ok = sum(c["verdict"] == "verified" for c in checks)
        n_bad = sum(c["verdict"] == "refuted" for c in checks)
        checkable = n_ok + n_bad
        halluc = (n_bad / checkable) if checkable else None
        self.stats.update({"claims_checked": len(checks), "claims_verified": n_ok,
                           "claims_refuted": n_bad, "kernel_restarts": self.kernel.restarts,
                           "llm_calls": self.llm.calls,
                           "claim_error_rate": None if halluc is None else round(halluc, 3)})

        md = [f"# Analysis report: `{Path(self.csv_path).name}`", "",
              f"_Goal: {self.goal}_  ", f"_Model: {self.llm.model} · {datetime.now():%Y-%m-%d %H:%M}_", "",
              report, "", "## Self-verification", ""]
        if checks:
            rate = "n/a" if halluc is None else f"{halluc:.0%}"
            md += [f"**{n_ok}/{checkable} specific claims verified against the data. Claim error rate: {rate}.**", "",
                   "Each claim's true value was recomputed with the code shown. Vague statements are not scored.", "",
                   "| Verdict | Claim | Report says | Data says | Check |", "|---|---|---|---|---|"]
            icon = {"verified": "✅", "refuted": "❌", "uncheckable": "⚠️"}
            def cell(x):
                return str(x).replace("|", "/")[:80]
            for c in checks:
                md.append(f"| {icon[c['verdict']]} {c['verdict']} | {cell(c['claim'])} | {cell(c['stated'])} | "
                          f"{cell(c['actual'])} | `{cell(c['check'])}` |")
        md += ["", "## Appendix: the code behind each finding", ""]
        for i, f in enumerate(self.findings, 1):
            md += [f"### {i}. {f['question']}", "", f"**Finding:** {f['finding']}", ""]
            if f.get("measured_by_scan"):
                md += ["_The model's own code didn't reproduce this lead, so the scan's code measured it._", ""]
            if f["chart"]:
                md += [f"![chart]({f['chart']})", ""]
            md += ["```python", f["code"], "```", "", "<details><summary>Output</summary>", "",
                   "```", f["output"][:3000], "```", "</details>", ""]
        md += ["## Run stats", "", "```json", json.dumps(self.stats, indent=2), "```"]

        out = self.run_dir / "report.md"
        out.write_text("\n".join(md), encoding="utf-8")
        (self.run_dir / "stats.json").write_text(json.dumps(self.stats, indent=2))
        self.tracer.log("done", report=str(out), **self.stats)
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--goal", default=None)
    ap.add_argument("--questions", type=int, default=5)
    ap.add_argument("--model", default=None, help="Ollama model (default: $OLLAMA_MODEL or qwen2.5:14b)")
    ap.add_argument("--timeout", type=int, default=60, help="seconds per code cell")
    args = ap.parse_args()
    agent = DataAnalystAgent(args.csv, llm=LLM(args.model), goal=args.goal,
                             n_questions=args.questions, cell_timeout=args.timeout)
    path = agent.run()
    print(f"\nReport: {path}")


if __name__ == "__main__":
    main()
