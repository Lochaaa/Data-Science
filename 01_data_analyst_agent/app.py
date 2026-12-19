"""Web UI for the data analyst agent.

    streamlit run app.py

Pick the sample data or upload a CSV, choose a model, and watch the agent work:
the anomaly scan, the plan, every code cell (with retries and self-fixes), the
report and the self-check. For the sample data it also scores the run against
the planted anomalies.

The agent itself is untouched: the app runs `agent.py` as a separate process and
follows the run's `trace.jsonl` as it grows. So the UI shows exactly what the
command line would produce, and a run started here is a normal run in `runs/`.
"""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
UPLOADS = HERE / "uploads"
SAMPLE = HERE / "sample_data" / "sales.csv"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:14b")
ICON = {"verified": "✅", "refuted": "❌", "uncheckable": "⚠️"}

st.set_page_config(page_title="Data Analyst Agent", page_icon="📊", layout="wide")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=30, show_spinner=False)
def ollama_models() -> list[str] | None:
    """Models installed in the local Ollama, or None if Ollama isn't reachable."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        r.raise_for_status()
        return sorted(m["name"] for m in r.json().get("models", []))
    except (requests.RequestException, ValueError, KeyError):
        return None


def run_dirs() -> list[Path]:
    if not RUNS.exists():
        return []
    return sorted((p for p in RUNS.iterdir() if p.is_dir() and (p / "trace.jsonl").exists()), reverse=True)


def read_trace(run: Path) -> list[dict]:
    path = run / "trace.jsonl"
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            break  # a line still being written
    return events


def is_sample(csv: str | None) -> bool:
    return bool(csv) and Path(csv).resolve() == SAMPLE.resolve()


def ensure_sample() -> None:
    if not SAMPLE.exists():
        subprocess.run([sys.executable, "make_sample.py"], cwd=SAMPLE.parent, check=True,
                       capture_output=True)


def prepare_upload(name: str, data: bytes) -> tuple[Path | None, str]:
    """Save an uploaded CSV in a form agent.py can read, or explain why it can't be read.

    Handles two common cases without touching the agent: notes or documentation at the top of
    the file (lines starting with #, as in R dataset exports) and a ; or tab separator.
    Returns (path, note): path is None if the file can't be read; note says what was done."""
    UPLOADS.mkdir(exist_ok=True)
    out = UPLOADS / Path(name).name
    try:
        df = pd.read_csv(io.BytesIO(data))
        if df.shape[1] > 1:
            out.write_bytes(data)
            return out, ""
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError):
        pass
    lines = data.splitlines(keepends=True)
    skip = 0
    while skip < len(lines) and (lines[skip].lstrip().startswith(b"#") or not lines[skip].strip()):
        skip += 1
    body = b"".join(lines[skip:])
    for sep, label in ((",", "comma"), (";", "semicolon"), ("\t", "tab")):
        try:
            df = pd.read_csv(io.BytesIO(body), sep=sep)
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError):
            continue
        if df.shape[1] > 1 and len(df):
            notes = []
            if skip:
                notes.append(f"skipped {skip} note lines at the top")
            if sep == ",":
                out.write_bytes(body)
            else:
                df.to_csv(out, index=False)
                notes.append(f"read it as {label}-separated")
            return out, "Fixed the file before the run: " + " and ".join(notes) + f". It has {len(df):,} rows."
    return None, ("Couldn't read this file as a table. Check that it is a CSV with a header row "
                  "and one row per line.")


def run_label(run: Path) -> str:
    start = next((e for e in read_trace(run) if e["kind"] == "start"), {})
    name = Path(start.get("csv", "?")).name
    stamp = run.name
    when = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} {stamp[9:11]}:{stamp[11:13]}" if len(stamp) >= 13 else stamp
    return f"{when} · {name} · {start.get('model', '?')}"


# --------------------------------------------------------------------------- #
# Rendering the agent's steps (used live, and again when reopening a run)
# --------------------------------------------------------------------------- #
class StepView:
    """Turns trace events into Streamlit elements, appending as events arrive."""

    def __init__(self, box, expand_cells: bool):
        self.box = box
        self.expand = expand_cells
        self.questions: list[str] = []
        self.q_boxes: dict[str, object] = {}
        self.fc_box = None
        self.n_checks = 0

    def stage(self, events: list[dict]) -> str:
        """A one-line description of what the agent is doing now."""
        if not events:
            return "Starting…"
        k = events[-1]["kind"]
        if k == "start":
            return "Profiling the data, running the anomaly scan and planning questions…"
        if k in ("plan", "cell", "finding", "gave_up"):
            done = sum(e["kind"] in ("finding", "gave_up") for e in events)
            if done < len(self.questions):
                return f"Answering question {done + 1} of {len(self.questions)} with code…"
            return "Writing the report…"
        if k in ("report_written", "fact_check"):
            return f"Fact-checking the report's claims ({self.n_checks} checked)…"
        return "Done"

    def _q_box(self, question: str):
        if question not in self.q_boxes:
            n = (self.questions.index(question) + 1) if question in self.questions else len(self.q_boxes) + 1
            with self.box:
                self.q_boxes[question] = st.expander(f"Q{n}. {question}", expanded=self.expand)
        return self.q_boxes[question]

    def add(self, e: dict) -> None:
        k = e["kind"]
        if k == "start":
            with self.box:
                st.markdown(f"**Started** · model `{e.get('model')}` · data `{Path(e.get('csv', '')).name}`  \n"
                            f"_Goal: {e.get('goal')}_")
        elif k == "plan":
            self.questions = list(e.get("questions", []))
            signals = e.get("signals", [])
            with self.box:
                st.markdown(f"#### 🔎 Anomaly scan: {len(signals)} lead{'s' if len(signals) != 1 else ''}")
                st.markdown("\n".join(f"- {s}" for s in signals) or "_No leads found._")
                st.markdown(f"#### 🗺️ Plan: {len(self.questions)} questions")
                st.markdown("\n".join(f"{i}. {q}" for i, q in enumerate(self.questions, 1)))
                st.markdown("#### 🧪 Code cells")
        elif k == "cell":
            with self._q_box(e["question"]):
                ok = e.get("ok")
                tag = "✅ ran" if ok else "❌ failed"
                if ok and e.get("attempt", 1) > 1:
                    tag = "🔧 self-fixed, ran"
                st.markdown(f"**Attempt {e.get('attempt')}: {tag}** · {e.get('t', 0):.0f}s")
                st.code(e.get("code", ""), language="python")
                out = (e.get("output") or "").strip()
                if out:
                    st.code(out[:1500] + ("\n…" if len(out) > 1500 else ""), language="text")
        elif k == "gave_up":
            with self._q_box(e["question"]):
                st.error("Gave up after the maximum number of attempts.")
        elif k == "finding":
            with self._q_box(e["question"]):
                st.success(f"**Finding:** {e.get('finding', '')}")
        elif k == "report_written":
            with self.box:
                st.markdown(f"#### 📝 Report written ({e.get('chars', 0):,} characters)")
                st.markdown("#### ✔️ Self-check")
                self.fc_box = st.container()
        elif k == "fact_check":
            self.n_checks += 1
            if self.fc_box is None:
                with self.box:
                    self.fc_box = st.container()
            with self.fc_box:
                st.markdown(f"{ICON.get(e.get('verdict'), '•')} {e.get('claim', '')}  \n"
                            f"<small>report says <code>{e.get('stated')}</code>, data says "
                            f"<code>{e.get('actual')}</code></small>", unsafe_allow_html=True)
        elif k == "done":
            with self.box:
                st.markdown(f"**Finished in {e.get('t', 0):.0f}s.**")


# --------------------------------------------------------------------------- #
# Starting, following and stopping a run
# --------------------------------------------------------------------------- #
def start_run(csv: Path, goal: str, model: str, n_questions: int, timeout: int) -> None:
    RUNS.mkdir(exist_ok=True)
    before = {p.name for p in RUNS.iterdir()}
    log = tempfile.NamedTemporaryFile("w", suffix=".log", delete=False, encoding="utf-8")
    cmd = [sys.executable, "agent.py", str(csv), "--model", model,
           "--questions", str(n_questions), "--timeout", str(timeout)]
    if goal.strip():
        cmd += ["--goal", goal.strip()]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "OLLAMA_URL": OLLAMA_URL}
    proc = subprocess.Popen(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, env=env)
    st.session_state.update(proc=proc, log=log.name, before=before, run=None, started=time.time())


def find_new_run() -> Path | None:
    new = [p for p in RUNS.iterdir() if p.is_dir() and p.name not in st.session_state.before]
    return sorted(new)[-1] if new else None


def stop_run() -> None:
    proc = st.session_state.get("proc")
    if proc and proc.poll() is None:
        proc.terminate()
    st.session_state.proc = None
    if st.session_state.get("run"):
        st.session_state.selected = st.session_state.run.name


def follow_live() -> None:
    """Tail trace.jsonl while agent.py runs, appending each new step to the page."""
    proc: subprocess.Popen = st.session_state.proc
    top = st.columns([4, 1])
    status = top[0].empty()
    stop_slot = top[1].empty()
    stop_slot.button("⏹ Stop run", on_click=stop_run, width="stretch")
    view = StepView(st.container(), expand_cells=True)
    shown = 0
    while True:
        run = st.session_state.run or find_new_run()
        st.session_state.run = run
        events = read_trace(run) if run else []
        for e in events[shown:]:
            view.add(e)
        shown = len(events)
        elapsed = time.time() - st.session_state.started
        status.info(f"⏳ {view.stage(events)}  ·  {elapsed:.0f}s elapsed")
        if proc.poll() is not None:
            break
        time.sleep(0.7)

    code = proc.returncode
    st.session_state.proc = None
    stop_slot.empty()
    log_text = Path(st.session_state.log).read_text(encoding="utf-8", errors="replace")
    if code != 0 or not (run and (run / "report.md").exists()):
        status.error(f"The agent stopped with exit code {code}.")
        if "Can't reach Ollama" in log_text:
            st.warning("Ollama isn't running. Start it (open the Ollama app, or run `ollama serve`) and try again.")
        with st.expander("Agent output", expanded="Can't reach Ollama" not in log_text):
            st.code(log_text[-3000:] or "(no output)", language="text")
        return
    st.session_state.selected = run.name
    st.rerun()


# --------------------------------------------------------------------------- #
# Showing a finished run
# --------------------------------------------------------------------------- #
def markdown_with_images(md: str, run: Path) -> None:
    """st.markdown can't load local images, so split them out and use st.image."""
    parts = re.split(r"!\[[^\]]*\]\(([^)]+)\)", md)
    for i, part in enumerate(parts):
        if i % 2:
            img = run / part
            if img.exists():
                st.image(str(img), width=640)
        elif part.strip():
            st.markdown(part, unsafe_allow_html=True)


def split_report(md: str) -> tuple[str, str, str]:
    narrative, _, rest = md.partition("## Self-verification")
    check, _, appendix = rest.partition("## Appendix: the code behind each finding")
    appendix = appendix.split("## Run stats")[0]
    return narrative, check, appendix


def score(run: Path) -> str:
    res = subprocess.run([sys.executable, "score_run.py", str(run)], cwd=HERE, capture_output=True,
                         text=True, encoding="utf-8", errors="replace",
                         env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return (res.stdout + res.stderr).strip()


def show_run(run: Path) -> None:
    events = read_trace(run)
    start = next((e for e in events if e["kind"] == "start"), {})
    report_path = run / "report.md"
    stats = json.loads((run / "stats.json").read_text()) if (run / "stats.json").exists() else {}
    st.subheader(f"Run {run_label(run)}")
    if not report_path.exists():
        st.warning("This run has no report (it was stopped or crashed). Its steps are below.")

    sample = is_sample(start.get("csv"))
    score_text = score(run) if sample and report_path.exists() else ""
    m = re.search(r"Planted anomalies found: (\d+)/(\d+)", score_text)

    if stats:
        cols = st.columns(6)
        checkable = stats.get("claims_verified", 0) + stats.get("claims_refuted", 0)
        rate = stats.get("claim_error_rate")
        cols[0].metric("Anomalies found", f"{m.group(1)}/{m.group(2)}" if m else "n/a",
                       help="Only for the sample data, which has 4 hidden anomalies.")
        cols[1].metric("Claims verified", f"{stats.get('claims_verified', 0)}/{checkable}")
        cols[2].metric("Claim error rate", "n/a" if rate is None else f"{rate:.0%}",
                       help="Share of specific claims the self-check refuted. The checker can be wrong too: read the table.")
        cols[3].metric("Code cells run", stats.get("cells_run", 0))
        cols[4].metric("Self-fixes", stats.get("self_fixes", 0), help="Cells that failed, then worked on a retry.")
        cols[5].metric("Questions failed", stats.get("questions_failed", 0))

    tabs = ["📄 Report", "✔️ Self-check", "🧭 Agent steps", "🧾 Code appendix"]
    if sample:
        tabs.append("🎯 Score")
    t = st.tabs(tabs)
    md = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    narrative, check, appendix = split_report(md)

    with t[0]:
        if md:
            markdown_with_images(narrative, run)
            st.download_button("Download report.md", md, file_name=f"report_{run.name}.md")
        else:
            st.info("No report.")
    with t[1]:
        rows = [e for e in events if e["kind"] == "fact_check"]
        if rows:
            first = check.strip().splitlines()[0] if check.strip() else ""
            st.markdown(first)
            df = pd.DataFrame([{"Verdict": f"{ICON.get(r['verdict'], '')} {r['verdict']}", "Claim": r.get("claim"),
                                "Report says": str(r.get("stated")), "Data says": str(r.get("actual"))}
                               for r in rows])
            st.dataframe(df, width="stretch", hide_index=True)
            st.caption("Each claim's true value was recomputed with code on the raw data. "
                       "Vague statements are not scored. The check code is in the Agent steps tab and in report.md.")
        else:
            st.info("No claims were checked in this run.")
    with t[2]:
        view = StepView(st.container(), expand_cells=False)
        for e in events:
            view.add(e)
    with t[3]:
        markdown_with_images(appendix, run) if appendix.strip() else st.info("No appendix.")
    if sample:
        with t[4]:
            st.markdown("`score_run.py` checks whether the report names each planted anomaly "
                        "(segment, column and effect in one finding).")
            st.code(score_text or "No report to score.", language="text")


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.title("📊 Autonomous Data Analyst Agent")
st.caption("Upload a CSV. A local model (Ollama) profiles it, scans for anomalies, plans questions, writes and "
           "runs pandas code (fixing its own errors), writes a report, then fact-checks that report against the data.")

running = st.session_state.get("proc") is not None and st.session_state.proc.poll() is None

with st.sidebar:
    st.header("New run")
    source = st.radio("Data", ["Sample sales data (4 planted anomalies)", "Upload a CSV"], disabled=running)
    upload = None
    if source == "Upload a CSV":
        upload = st.file_uploader("CSV file", type=["csv"], disabled=running)
    goal = st.text_area("Goal (optional)", placeholder="e.g. Why did churn rise in Q3?", disabled=running)

    models = ollama_models()
    if models is None:
        st.warning(f"Can't reach Ollama at {OLLAMA_URL}. Start Ollama, then reload.")
        model = st.text_input("Model", DEFAULT_MODEL, disabled=running)
    elif not models:
        st.warning("Ollama has no models. Run `ollama pull qwen2.5:14b`.")
        model = st.text_input("Model", DEFAULT_MODEL, disabled=running)
    else:
        idx = models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0
        model = st.selectbox("Model", models, index=idx, disabled=running,
                             help="qwen2.5:14b is the default; qwen2.5:7b is faster.")
    with st.expander("Settings"):
        n_q = st.slider("General questions", 2, 10, 5, disabled=running,
                        help="One extra question is added for every lead the anomaly scan finds.")
        timeout = st.slider("Seconds per code cell", 10, 180, 60, disabled=running)

    can_run = not running and (source.startswith("Sample") or upload is not None)
    if st.button("▶ Run the agent", type="primary", disabled=not can_run, width="stretch"):
        if source.startswith("Sample"):
            ensure_sample()
            csv = SAMPLE
        else:
            csv, note = prepare_upload(upload.name, upload.getvalue())
            if note:
                (st.info if csv else st.error)(note)
        if csv:
            start_run(csv, goal, model, n_q, timeout)
            running = True

    st.divider()
    st.header("Past runs")
    past = run_dirs()
    if past:
        names = [p.name for p in past]
        sel = st.session_state.get("selected")
        choice = st.selectbox("Open a run", names, index=names.index(sel) if sel in names else 0,
                              format_func=lambda n: run_label(RUNS / n), disabled=running)
        if not running:
            st.session_state.selected = choice
    else:
        st.caption("No runs yet.")

if running:
    follow_live()
elif st.session_state.get("selected") and (RUNS / st.session_state.selected).exists():
    show_run(RUNS / st.session_state.selected)
else:
    st.info("Choose the sample data or upload a CSV in the sidebar, then press **Run the agent**. "
            "A run takes about 2–3 minutes with qwen2.5:14b on a 16 GB GPU.")
    if SAMPLE.exists():
        st.markdown("**Sample data preview**")
        st.dataframe(pd.read_csv(SAMPLE, nrows=10), width="stretch", hide_index=True)
