"""Autonomous Data Analyst Agent.

Give it a CSV. It profiles the data, plans an analysis, writes and runs pandas
code cell by cell (fixing its own errors), hunts for anomalies, writes a report,
and then FACT-CHECKS its own report by turning every numeric claim into code
and re-running it. The share of claims that fail is the run's hallucination rate.

    python agent.py data.csv
    python agent.py data.csv --goal "Why did revenue drop in Q3?" --questions 6
"""
from __future__ import annotations

import argparse
import json
import textwrap
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from kernel import Kernel
from llm import LLM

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
        if pd.api.types.is_numeric_dtype(s):
            info += f", min={s.min():.4g}, median={s.median():.4g}, max={s.max():.4g}"
        else:
            top = s.astype(str).value_counts().head(3).index.tolist()
            info += f", examples={top}"
        lines.append(info)
    lines += ["", "First 5 rows:", df.head().to_string(max_colwidth=30)]
    return "\n".join(lines)


class DataAnalystAgent:
    def __init__(self, csv_path: str, llm: LLM | None = None, goal: str | None = None,
                 n_questions: int = 5, max_attempts: int = 3, cell_timeout: int = 60,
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
            CHART_DIR = {str(self.chart_dir.resolve())!r}
            df = pd.read_csv({self.csv_path!r})
        """)
        self.kernel = Kernel(setup, timeout=cell_timeout)
        self.df = pd.read_csv(self.csv_path)
        self.profile = profile_dataframe(self.df)
        self.findings: list[dict] = []
        self.stats = {"cells_run": 0, "cell_errors": 0, "self_fixes": 0, "questions_failed": 0}

    # ---- 1. plan ----------------------------------------------------------
    def plan(self) -> list[str]:
        prompt = f"""Dataset profile:
{self.profile}

Analysis goal: {self.goal}

Propose exactly {self.n_questions} concrete analysis questions that can each be answered
with one pandas code cell on this data. Make the LAST question an anomaly / outlier hunt.
Prefer questions that compare groups, find drivers, or look at change over time.

Reply as JSON: {{"questions": ["...", "..."]}}"""
        out = self.llm.json(prompt, system=SYSTEM)
        qs = [q for q in out.get("questions", []) if isinstance(q, str)][: self.n_questions]
        self.tracer.log("plan", questions=qs)
        return qs

    # ---- 2. answer one question with code, self-repairing on errors ----------
    def answer(self, question: str, idx: int) -> dict | None:
        history = ""
        for attempt in range(1, self.max_attempts + 1):
            prompt = f"""Dataset profile (the DataFrame is already loaded as `df`):
{self.profile}

Question: {question}
{history}
Write ONE Python cell that answers the question using pandas.
Rules:
- `df`, `pd`, `np`, `plt` and CHART_DIR already exist. Don't re-read the file.
- PRINT every number you will rely on, with a label (e.g. print("mean revenue:", x)).
- Keep printed output short (use .head(10), round numbers).
- If a chart truly helps, save it: plt.savefig(f"{{CHART_DIR}}/q{idx}.png", dpi=110, bbox_inches="tight"); plt.close()
- No file deletion, shell or network calls.

Reply as JSON: {{"thought": "one line plan", "code": "python code"}}"""
            out = self.llm.json(prompt, system=SYSTEM)
            code = out.get("code", "")
            res = self.kernel.run(code)
            self.stats["cells_run"] += 1
            self.tracer.log("cell", question=question, attempt=attempt, ok=res["ok"],
                            code=code, output=res["output"][:2000])
            if res["ok"] and res["output"].strip():
                if attempt > 1:
                    self.stats["self_fixes"] += 1
                return self.summarise(question, code, res["output"], idx)
            self.stats["cell_errors"] += 1
            reason = res["output"][-1500:] if not res["ok"] else "The cell printed nothing. Print the results."
            history = f"\nYour previous attempt #{attempt}:\n```python\n{code}\n```\nIt failed with:\n{reason}\nFix it.\n"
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
        f = {"question": question, "code": code, "output": output, "finding": out.get("finding", ""),
             "interesting": bool(out.get("interesting", False)),
             "chart": f"charts/{chart.name}" if chart.exists() else None}
        self.tracer.log("finding", question=question, finding=f["finding"])
        return f

    # ---- 3. report --------------------------------------------------------
    def write_report(self) -> str:
        bullets = "\n".join(f"{i+1}. Q: {f['question']}\n   Finding: {f['finding']}"
                            for i, f in enumerate(self.findings))
        prompt = f"""You analysed a dataset. Goal: {self.goal}

Verified findings (computed by code):
{bullets}

Write a concise markdown report with sections:
## Executive summary (3-5 bullets)
## Key findings (one short paragraph per finding)
## Anomalies
## Caveats and next steps

Use ONLY numbers from the findings above. Do not invent figures.
Reply as JSON: {{"markdown": "..."}}"""
        md = self.llm.json(prompt, system=SYSTEM).get("markdown", "")
        self.tracer.log("report_written", chars=len(md))
        return md

    # ---- 4. fact-check the report against the data -------------------------
    def fact_check(self, report_md: str, max_claims: int = 12) -> list[dict]:
        prompt = f"""Dataset profile (DataFrame `df`):
{self.profile}

Report:
{report_md}

Extract up to {max_claims} specific, checkable factual claims from the report (numbers,
rankings, comparisons). For each, write ONE Python expression that evaluates to True if
the claim is correct on `df` (allow ~2% tolerance for rounded numbers, e.g.
abs(x - 123.4) / 123.4 < 0.02). Expressions may use df, pd, np. One line each, no assignments.

Reply as JSON: {{"claims": [{{"claim": "...", "check": "python expression"}}]}}"""
        claims = self.llm.json(prompt, system=SYSTEM).get("claims", [])[:max_claims]
        results = []
        for c in claims:
            expr = str(c.get("check", "")).strip()
            res = self.kernel.run(f"__r = bool({expr})\nprint('__RESULT__', __r)")
            if res["ok"] and "__RESULT__ True" in res["output"]:
                verdict = "verified"
            elif res["ok"] and "__RESULT__ False" in res["output"]:
                verdict = "refuted"
            else:
                verdict = "uncheckable"
            results.append({"claim": c.get("claim", ""), "check": expr, "verdict": verdict})
            self.tracer.log("fact_check", claim=c.get("claim", ""), verdict=verdict)
        return results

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
                           "hallucination_rate": None if halluc is None else round(halluc, 3)})

        md = [f"# Analysis report: `{Path(self.csv_path).name}`", "",
              f"_Goal: {self.goal}_  ", f"_Model: {self.llm.model} · {datetime.now():%Y-%m-%d %H:%M}_", "",
              report, "", "## Self-verification", ""]
        if checks:
            rate = "n/a" if halluc is None else f"{halluc:.0%}"
            md += [f"**{n_ok}/{checkable} checkable claims verified against the data. Hallucination rate: {rate}.**", "",
                   "| Verdict | Claim | Check |", "|---|---|---|"]
            icon = {"verified": "✅", "refuted": "❌", "uncheckable": "⚠️"}
            for c in checks:
                md.append(f"| {icon[c['verdict']]} {c['verdict']} | {c['claim'].replace('|', '/')} | `{c['check'].replace('|', '/')}` |")
        md += ["", "## Appendix: the code behind each finding", ""]
        for i, f in enumerate(self.findings, 1):
            md += [f"### {i}. {f['question']}", "", f"**Finding:** {f['finding']}", ""]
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
