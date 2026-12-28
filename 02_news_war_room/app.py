"""News war room in the browser: pick a stock, watch the agents argue, read the briefing.

    streamlit run app.py

The debate itself is war_room.py, unchanged from the command line. It runs in a background
thread, so clicking around the page does not interrupt it, and every run is saved in briefings/.
"""
from __future__ import annotations

import html
import json
import re
import threading
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from audit import CITE_RE, as_texts, audit_run, hard_issues
from benchmark import STOCKS
from data_sources import fetch_news, fetch_prices, nse_stocks, offline_news, offline_prices
from llm import DEFAULT_MODEL, LLM, OLLAMA_URL
from look import cited, news_rows, price_line, style
from nse_mcp import nse_facts
from stories import is_news, names_company
from war_room import WarRoom, show

BRIEFINGS = Path(__file__).resolve().parent / "briefings"
DEMO, OTHER = "Demo company (works offline)", "Another stock…"
SPEAKER = {
    "analyst": "Analyst",
    "critic": "Critic",
    "analyst_rebuttal": "Analyst replies",
    "judge": "Judge",
}
MISTAKES = {  # audit.py's kinds of issue, in plain words
    "invalid_id": "AI mistake: it named a source that doesn't exist",
    "wrong_number": "AI mistake: wrong number",
    "lost_sign": "AI mistake: it left out a minus sign",
    "wrong_trend": "AI mistake: this isn't true",
    "miscited": "AI mistake: real number, wrong source",
}
RECENT = 5  # past checks shown as tiles
STANCES = ("bullish", "bearish", "neutral")  # each has its own colour in style.css
FACT_NAMES = {
    "last_close": "Last close", "as_of": "Prices up to", "return_1d_pct": "1-day return", "return_5d_pct": "5-day return",
    "return_20d_pct": "20-day return", "return_120d_pct": "120-day return",
    "volatility_20d_annual_pct": "Volatility, last 20 days (yearly rate)",
    "volatility_1y_annual_pct": "Volatility, last year", "rsi_14": "RSI (14 days)", "sma_50": "50-day average price",
    "sma_200": "200-day average price", "drawdown_from_1y_high_pct": "Below 1-year high",
    "volume_5d_vs_60d_avg": "Volume, last 5 days vs 60-day average", "above_sma_50": "Above 50-day average",
    "above_sma_200": "Above 200-day average", "golden_cross": "50-day average above 200-day (golden cross)",
    "vs_nifty50_1m": "Compared with Nifty 50, 1 month", "vs_nifty50_6m": "Compared with Nifty 50, 6 months",
    "nifty50_return_1d_pct": "Nifty 50, 1-day return", "beta_6m": "Beta to Nifty 50, 6 months",
    "nse_stocks_up_today_pct": "NSE stocks that rose that day", "india_vix": "India VIX (expected market swings)",
    "corporate_actions_1y": "Dividends, splits and bonuses, last year",
    "news_weighted_sentiment": "News sentiment", "news_positive": "Positive stories", "news_negative": "Negative stories",
}


# --------------------------------------------------------------------------- #
# Running a debate in the background
# --------------------------------------------------------------------------- #
class Stopped(Exception):
    pass


def real_news(headlines: list[dict], company: str, ticker: str) -> int:
    """How many headlines are news, not price pages or adverts, and mention the company."""
    return sum(is_news(h["title"]) and names_company(h["title"], company, ticker) for h in headlines)


class Job:
    """One debate running in a thread. The page only reads from it; the thread never touches Streamlit."""

    def __init__(self, ticker: str, company: str, model: str, days: int, rounds: int, nse: bool):
        self.ticker, self.company, self.model, self.days, self.rounds = ticker, company, model, days, rounds
        self.nse = nse
        self.steps: list[str] = ["Fetching headlines and prices…"]
        self.turns: list[tuple[str, dict, dict]] = []
        self.path: Path | None = None
        self.error: str | None = None
        self.stop = False
        self.done = False
        threading.Thread(target=self._run, daemon=True).start()

    def _step(self, text: str) -> None:
        if self.stop:
            raise Stopped
        self.steps.append(text.strip())

    def _run(self) -> None:
        try:
            if self.ticker == "ASHOKA.DEMO":
                headlines, prices, extra = offline_news(), offline_prices(), {}
            else:
                headlines, prices = fetch_news(self.company, days=self.days), fetch_prices(self.ticker)
                if real_news(headlines, self.company, self.ticker) < 3 and self.days < 30:
                    self._step("Little news, so looking back 30 days…")
                    headlines = fetch_news(self.company, days=30)
                if not real_news(headlines, self.company, self.ticker):
                    raise RuntimeError(f"No real news about “{self.company}” in the last 30 days, "
                                       "so there is nothing to debate. Small companies often have no news.")
                extra = nse_facts(self.ticker, on_step=self._step) if self.nse else {}
            room = WarRoom(LLM(self.model), self.company, self.ticker, rounds=self.rounds, out_dir=str(BRIEFINGS),
                           on_step=self._step, on_turn=lambda *turn: self.turns.append(turn))
            self.path = room.run(headlines, prices, extra).with_suffix(".json")
        except Stopped:
            self.error = "Stopped. Nothing was saved."
        except requests.RequestException as e:
            self.error = f"Could not fetch the news: {e.__class__.__name__}. Check your internet connection."
        except Exception as e:  # shown on the page; a thread's traceback would go unseen
            self.error = str(e) or e.__class__.__name__
        finally:
            self.done = True


@st.cache_data(ttl=86400, show_spinner="Loading the list of NSE stocks…")
def stock_list() -> dict[str, str]:
    """{label in the picker: ticker}: the well-known ones first, then every other NSE stock by name."""
    rest = sorted(((name, t) for t, name in nse_stocks().items() if t not in STOCKS), key=lambda x: x[0].lower())
    known = sorted((name, t) for t, name in STOCKS.items())
    return {f"{name} ({t.removesuffix('.NS')})": t for name, t in known + rest}


@st.cache_data(ttl=20, show_spinner=False)
def ollama_models() -> list[str] | None:
    """Chat models installed in Ollama, or None if it can't be reached."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        r.raise_for_status()
        return sorted(m["name"] for m in r.json().get("models", []) if "embed" not in m["name"])
    except (requests.RequestException, ValueError, KeyError):
        return None


# --------------------------------------------------------------------------- #
# Reading saved briefings
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False, max_entries=200)
def load(path: str, _mtime: float) -> dict | None:
    """A saved run, or None if it was made before the evidence audit existed or can't be read."""
    try:
        run = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(run, dict) or "judge_grounding" not in run:
        return None
    stem = Path(path).stem  # RELIANCE_NS_20261228_181734
    stamp = pd.to_datetime(stem[-15:], format="%Y%m%d_%H%M%S", errors="coerce")
    run.setdefault("meta", {"company": run["metrics"]["company"], "ticker": stem[:-16].replace("_", "."), "model": "?"})
    recheck(run)
    run["when"] = f"{stamp:%d %b %Y, %H:%M}" if pd.notna(stamp) else "unknown time"
    run["when_short"] = f"{stamp:%d %b %H:%M}" if pd.notna(stamp) else stem
    return run


def recheck(run: dict) -> None:
    """Apply today's fact-check rules to an older briefing, which was checked with the rules of its day."""
    turns = [d["grounding"] for d in run["debate"]] + [run["judge_grounding"]]
    for old, new in zip(turns, audit_run(run, run["meta"]["company"]).values()):
        corrected = max(0, len(old["errors_in_draft"]) - len(hard_issues(old)))
        new["errors_in_draft"] = old["errors_in_draft"][:corrected] + hard_issues(new)
        old.clear()
        old.update(new)


def saved_runs() -> dict[str, dict]:
    files = sorted(BRIEFINGS.glob("*.json"), key=lambda f: f.stem[-15:], reverse=True)
    runs = {str(f): load(str(f), f.stat().st_mtime) for f in files}
    return {path: run for path, run in runs.items() if run}


# --------------------------------------------------------------------------- #
# Showing results
# --------------------------------------------------------------------------- #
def plain(text) -> str:
    """Model output and headlines as literal text: no accidental maths, links or colours."""
    return re.sub(r"([\\`*_\[\]$~<>#|])", r"\\\1", str(text))


def bullets(items) -> None:
    st.markdown("\n".join(f"- {plain(t)}" for t in as_texts(items)))


def stance(value) -> tuple[str, str]:
    """(word to show, colour name used in style.css)"""
    word = str(value or "?").lower()
    return word.capitalize(), word if word in STANCES else "neutral"


def describe(evidence_id: str, headlines: dict, facts: dict) -> str:
    if evidence_id in headlines:
        h = headlines[evidence_id]
        return f"**{evidence_id}** {plain(h['title'])} ({plain(h.get('source') or 'unknown source')})"
    name = evidence_id.removeprefix("Q:")
    if name in facts:
        return f"**{FACT_NAMES.get(name, plain(name))}** {show(name, facts[name])}"
    return f"**{plain(evidence_id)}** is not in the evidence"


def tag_for(run: dict | None):
    """How to show an evidence ID in the text: (short label, full text on hover)."""
    headlines, facts = (run["headlines"], run["facts"]) if run else ({}, {})

    def describe(i: str) -> tuple[str, str]:
        name = i.removeprefix("Q:")
        if i in headlines:
            return i, headlines[i]["title"]
        label = FACT_NAMES.get(name, i).split(" (")[0]
        return label, f"{label}: {show(name, facts[name])}" if name in facts else label
    return describe


def speech(parts: list[tuple[str, object]], run: dict | None) -> None:
    """parts: ("lead", text), ("head", text) or ("list", texts)"""
    describe, out = tag_for(run), []
    for kind, content in parts:
        if kind == "list":
            items = "".join(f"<li>{cited(t, describe)}</li>" for t in as_texts(content))
            out.append(f"<ul>{items}</ul>" if items else "")
        elif content:
            out.append(f'<p class="{kind}">{cited(content, describe)}</p>')
    st.html(f'<div class="speech">{"".join(out)}</div>')


def turn_view(number: int, role: str, content: dict, report: dict, run: dict | None = None) -> None:
    """One speaker's turn: the analyst on the left, the critic on the right, the judge across. `run` adds the
    evidence behind the citations once the run is saved."""
    side = {"critic": "critic", "judge": "judge"}.get(role, "analyst")
    with st.container(key=f"turn_{side}_{number}"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.markdown(f"#### {SPEAKER[role]}", width="content")
            position = {"analyst": "stance", "analyst_rebuttal": "revised_stance", "judge": "verdict"}.get(role)
            if position:
                word, kind = stance(content.get(position))
                st.html(f'<span class="tag {kind}">{html.escape(word)}</span>', width="content")
        if role == "critic":
            speech([("lead", content.get("strongest_counter_argument")), ("list", content.get("objections"))], run)
        elif role == "judge":
            speech([("lead", content.get("summary"))], run)
        elif role == "analyst":
            speech([("lead", content.get("thesis")), ("list", content.get("key_points"))], run)
        else:
            parts = [("lead", content.get("revised_thesis"))]
            for head, key in (("Accepts", "concessions"), ("Disputes", "rebuttals")):
                if as_texts(content.get(key)):
                    parts += [("head", head), ("list", content[key])]
            speech(parts, run)
        for issue in hard_issues(report):
            st.warning(plain(issue["detail"]), title=MISTAKES[issue["kind"]])
        corrected = len(report["errors_in_draft"]) - len(hard_issues(report))
        if corrected > 0:
            st.caption(f"{corrected} {'mistake' if corrected == 1 else 'mistakes'} corrected after the fact check")
        sources = list(dict.fromkeys(CITE_RE.findall(json.dumps(
            {k: v for k, v in content.items() if k != "ignored_evidence"}, ensure_ascii=False))))
        if run and sources:
            with st.expander(f"Evidence cited ({len(sources)})"):
                st.markdown("\n".join(f"- {describe(c, run['headlines'], run['facts'])}" for c in sources))


def price_chart(run: dict) -> None:
    closes = run.get("closes")
    if not closes:
        st.caption("This run was saved without its price history. New runs include a chart.")
        return
    df = pd.DataFrame({"Date": list(closes), "Close": list(closes.values())})
    df["50-day average"] = df["Close"].rolling(50).mean().round(2)
    df["200-day average"] = df["Close"].rolling(200).mean().round(2)
    lines = [("Close", "solid", 2.5), ("50-day average", "dashed", 1.5), ("200-day average", "dotted", 1.5)]
    st.echarts_chart(
        {
            "color": ["#1b1013", "#1238ff", "#c98a72"],
            "legend": {},
            "tooltip": {"trigger": "axis", "valueFormatter": "%,.2f"},
            "dataset": {"source": df},
            "xAxis": {"type": "time"},
            "yAxis": {"scale": True},
            "series": [{"type": "line", "name": name, "showSymbol": False, "encode": {"x": "Date", "y": name},
                        "lineStyle": {"type": style, "width": width}} for name, style, width in lines],
        },
        height=360, key="price_chart",
        alt=f"{run['meta']['company']} daily closing price over the last year, last at {run['facts']['last_close']}",
    )


def briefing_view(path: str, run: dict) -> None:
    meta, facts, sent, metrics, verdict = (run[k] for k in ("meta", "facts", "sentiment", "metrics", "verdict"))
    reports = [d["grounding"] for d in run["debate"]] + [run["judge_grounding"]]
    left = [i for r in reports for i in hard_issues(r)]

    word, kind = stance(verdict.get("verdict"))
    with st.container(key=f"band_{kind}"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.subheader(plain(meta["company"]), width="content", anchor=False)
            model = "" if meta["model"] == "?" else f" · {plain(meta['model'])}"
            st.caption(f"{plain(meta['ticker'])} · {run['when']}{model} · {metrics['seconds']:.0f} s", width="content")
        st.html(f'<p class="verdict"><span class="unseen">Verdict: </span>{html.escape(word)}<i></i></p>')
        words, line = st.columns([1.15, 1], gap="large", vertical_alignment="bottom")
        words.markdown(plain(verdict.get("summary", "")))
        if run.get("closes"):
            line.html(price_line(run["closes"]))

    with st.container(key="figures_wrong" if left else "figures"), st.grid(4):
        day = facts.get("return_1d_pct")
        st.metric("Last close", f"{facts['last_close']:,.2f}", None if day is None else f"{day:+.2f}% in 1 day",
                  delta_color="off")
        st.metric("20-day return", show("return_20d_pct", facts["return_20d_pct"]) if "return_20d_pct" in facts else "Too new")
        st.metric("News sentiment", f"{sent['weighted_sentiment']:+.2f}",
                  help="From -1 (very negative) to +1 (very positive). Repeated stories are merged.")
        st.metric("AI mistakes found", len(left),
                  help="Statements that were still wrong after the AI had one chance to fix them. They are the model's "
                       f"mistakes, not a fault in this page. {metrics['numbers_checked']} numbers were compared with the evidence in code.")

    debate, news, prices, check = st.tabs(["Debate", "News", "Prices", "Fact check"])
    with debate:
        if left:
            st.markdown("The red notes mark things the AI got wrong and the fact check caught. The page itself is working.")
        for n, d in enumerate(run["debate"]):
            turn_view(n, d["role"], d["content"], d["grounding"], run)
        turn_view(len(run["debate"]), "judge", verdict, run["judge_grounding"], run)
        if as_texts(verdict.get("what_would_change_my_mind")):
            with st.container(key="mind"):
                st.markdown("#### What would change the judge’s mind")
                bullets(verdict["what_would_change_my_mind"])
        st.caption("The judge also gives a confidence, but it is almost always 0.7, so it is left out here.")
    with news:
        st.markdown(f"{metrics['headlines']} headlines: {metrics['not_news']} dropped as price or advert pages, "
                    f"the rest merged into **{metrics['stories']} stories**.")
        st.caption("The number is how the model rated each story, from -1 (bad for the stock) to +1 (good).")
        st.html(news_rows(run["headlines"]))
    with prices:
        price_chart(run)
        st.table({FACT_NAMES[k]: ("Yes" if v else "No") if isinstance(v, bool) else show(k, v)
                  for k, v in facts.items() if k in FACT_NAMES and not k.startswith("news_") and v is not None},
                 border="horizontal", width="content", alt="Price and market facts the agents could cite")
        if "vs_nifty50_6m" in facts or "india_vix" in facts:
            st.caption("Prices are from Yahoo Finance, or NSE for small (SME) stocks. The Nifty 50, market and dividend rows are from NSE, for personal, "
                       "non-commercial use.")
    with check:
        st.markdown("Plain code, not a model, checks that every cited source exists and that numbers, "
                    "moving-average claims and RSI claims match it. It can't judge whether the reasoning makes sense.")
        roles = [d["role"] for d in run["debate"]] + ["judge"]
        st.dataframe(pd.DataFrame([{"Speaker": SPEAKER[role], "Citations": r["citations"],
                                    "Numbers checked": r["numbers"], "Mistakes in draft": len(r["errors_in_draft"]),
                                    "Mistakes left": len(hard_issues(r))} for role, r in zip(roles, reports)]),
                     hide_index=True, alt="Fact-check result for each speaker")
        for role, r in zip(roles, reports):
            for i in r["errors_in_draft"]:
                st.markdown(f"- **{SPEAKER[role]}, first draft:** {plain(i['detail'])}")
        if left:
            st.warning("\n".join(f"- {plain(i['detail'])}" for i in left), title="AI mistakes left after correction")
        else:
            st.success("No mistakes found in this briefing.")
    markdown = Path(path).with_suffix(".md")
    if markdown.exists():
        st.download_button("Download briefing", markdown.read_text(encoding="utf-8"), file_name=markdown.name,
                           mime="text/markdown", icon=":material/download:", key="download")


@st.fragment(run_every=1)
def live_view(job: Job) -> None:
    if job.done:
        st.session_state.job = None
        if job.path:
            st.session_state.open_next = str(job.path)
        else:
            st.session_state.failed = job.error
        st.rerun()
    with st.container(key="band_live"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.subheader(f"The agents are discussing {plain(job.company)}", width="content", anchor=False)
            if st.button("Stop", key="stop", disabled=job.stop):
                job.stop = True
        st.html('<p class="verdict">Arguing<i></i></p>')
        status = st.status(plain("Stopping after this step…" if job.stop else job.steps[-1]))  # `with` would mark it done
        status.markdown("\n".join(f"- {plain(s)}" for s in job.steps))
    with st.container(key="live_turns"):
        for n, turn in enumerate(list(job.turns)):
            turn_view(n, *turn)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="News war room", page_icon=":material/forum:", layout="wide")
st.session_state.setdefault("job", None)
if "open_next" in st.session_state:  # a widget's value can only be set before the widget is drawn
    st.session_state.briefing = st.session_state.pop("open_next")

st.html(style((Path(__file__).resolve().parent / "style.css").read_text(encoding="utf-8")))
job: Job | None = st.session_state.job
models = ollama_models()
runs = saved_runs()

with st.container(key="hero"):
    with st.container(key="masthead", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.title("News War Room", anchor=False, width="content")
        with st.popover("Settings", icon=":material/tune:", width="content"):
            days = st.slider("Days of news", 1, 30, 7, key="days")
            nse = st.toggle("Add NSE's own data", value=True, key="nse",
                            help="For .NS stocks: comparison with the Nifty 50, market mood, dividends and splits.")
            rounds = st.segmented_control("Debate rounds", [1, 2, 3], default=1, required=True, key="rounds")
            options = models or [DEFAULT_MODEL]
            model = st.selectbox("Model", options, key="model",
                                 index=options.index(DEFAULT_MODEL) if DEFAULT_MODEL in options else 0)
    start = False
    if not job:
        st.html('<p class="ask">Check a stock<i></i></p>')
        names = stock_list()
        ticker = company = ""
        with st.container(key="ask", horizontal=True, vertical_alignment="bottom"):
            choice = st.selectbox("Which stock do you want to check?", [OTHER, DEMO, *names], index=None, key="stock",
                                  placeholder="Type a company name or symbol", label_visibility="collapsed")
            if choice == OTHER:
                ticker = st.text_input("Yahoo ticker", placeholder="WIPRO.NS", key="ticker",
                                       help="NSE stocks end in .NS, BSE stocks in .BO, US stocks have no ending.").strip().upper()
                company = st.text_input("Company name for the news search", placeholder="Wipro", key="company").strip()
            elif choice == DEMO:
                ticker, company = "ASHOKA.DEMO", "Ashoka Motors (fictional)"
            elif choice:
                ticker, company = names[choice], choice.rsplit(" (", 1)[0]
            start = st.button("Check this stock", type="primary", key="start",
                              disabled=not models or not (ticker and company))
        st.caption(f"Three AI voices argue about it for a minute or two, and code checks their facts. {len(names):,} NSE stocks. "
                   "For learning only: not investment advice, and it places no trades.")

if models is None:
    st.error("Start the Ollama app, then refresh this page. You can still read saved briefings.",
             title="Ollama isn't running")
if start:
    st.session_state.job = Job(ticker, company, model, days, rounds, nse)
    st.session_state.pop("failed", None)
    st.rerun()


def open_briefing(path: str) -> None:
    st.session_state.briefing = path
    st.session_state.pop("failed", None)


if job:
    live_view(job)
else:
    if st.session_state.get("failed"):
        st.error(plain(st.session_state.failed), title="The debate didn't finish")
    if runs:
        if st.session_state.get("briefing") not in runs:
            st.session_state.briefing = next(iter(runs))
        with st.container(key="recent", horizontal=True, vertical_alignment="center"):
            latest = {}  # one tile per company, its newest check
            for path, run in runs.items():
                latest.setdefault(run["meta"]["company"], (path, run))
            for n, (path, run) in enumerate(list(latest.values())[:RECENT]):
                word, kind = stance(run["verdict"].get("verdict"))
                now = "now" if path == st.session_state.briefing else "past"
                st.button(f"**{plain(run['meta']['company'])}**  \n{word}, {run['when_short'][:6]}", key=f"tile_{kind}_{now}_{n}",
                          on_click=open_briefing, args=(path,))
            if len(runs) > min(len(latest), RECENT):
                with st.popover(f"All {len(runs)}", width="content"):
                    st.selectbox("Open a saved briefing", list(runs), key="briefing",
                                 format_func=lambda p: f"{runs[p]['when_short']} · {runs[p]['meta']['company']}")
        briefing_view(st.session_state.briefing, runs[st.session_state.briefing])
    else:
        with st.container(key="empty"):
            st.info("Search for a company above and press **Check this stock**. The analyst speaks first.")
