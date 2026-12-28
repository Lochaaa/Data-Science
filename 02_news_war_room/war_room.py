"""Multi-Agent News War Room.

Six agents argue about a stock so you don't have to trust a single model's take:

  Scout     -> pulls recent headlines            (code, no LLM)
  Quant     -> computes price/technical facts, and for NSE stocks
               adds market facts from NSE         (code, no LLM)
  Sentiment -> scores every headline              (LLM, batched)
  Analyst   -> writes a thesis citing evidence    (LLM)
  Critic    -> attacks the thesis                 (LLM)
  Judge     -> weighs both sides, gives a verdict (LLM)

Every claim must cite evidence IDs (N3 = headline 3, Q:rsi_14 = a quant fact).
audit.py checks in plain code that each ID exists and that each number matches the evidence.
A speaker whose turn fails gets one chance to correct it; whatever is still wrong is shown in the briefing.

ANALYSIS AND EDUCATION ONLY. Not investment advice. Places no trades.

    python war_room.py --ticker RELIANCE.NS --query "Reliance Industries"
    python war_room.py --offline          # no internet needed (fictional company)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

from audit import Auditor, as_texts, audit_turn, hard_issues
from data_sources import fetch_news, fetch_prices, offline_news, offline_prices
from llm import LLM
from nse_mcp import nse_facts
from quant import price_facts
from stories import is_news, merge_stories

DISCLAIMER = ("_This is an automated analysis for learning purposes. It is not investment advice, "
              "may be wrong, and should not be used to make trading decisions._")
STANCES = ("bullish", "bearish", "neutral")


def show(name: str, value) -> str:
    """Facts with their unit. Without the % sign the model read return_1d_pct = 0.13 as 13%."""
    if name.removeprefix("Q:") == "rsi_14":  # told only the number, the model called 41.8 oversold
        return f"{value} ({'oversold, below 30' if value < 30 else 'overbought, above 70' if value > 70 else 'normal, between 30 and 70'})"
    if name.endswith("_pct") and isinstance(value, (int, float)):
        return f"{value:.2f}%" if "volatility" in name or "stocks_up" in name else f"{value:+.2f}%"
    return str(value)


# --------------------------------------------------------------------------- #
class Evidence:
    """Numbered evidence board shared by all agents."""

    def __init__(self, headlines: list[dict], facts: dict):
        self.headlines = {f"N{i+1}": h for i, h in enumerate(headlines)}
        self.facts = {f"Q:{k}": v for k, v in facts.items()}

    def render(self, with_sentiment: bool = True) -> str:
        lines = ["PRICE AND MARKET FACTS (computed, exact):"]
        lines += [f"  {k} = {show(k, v)}" for k, v in self.facts.items()]
        lines.append("\nHEADLINES:")
        for k, h in self.headlines.items():
            s = ""
            if with_sentiment and "sentiment" in h:
                s = f"  [sentiment {h['sentiment']:+.1f}, {h.get('relevance', '?')} relevance]"
            more = f", +{len(h['also'])} similar reports" if h.get("also") else ""
            lines.append(f"  {k}: {h['title']} ({h.get('source') or 'unknown'}{more}){s}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
class SentimentAgent:
    SYSTEM = "You are a financial news sentiment rater. Be calibrated; most headlines are mildly positive/negative."

    def __init__(self, llm: LLM, company: str):
        self.llm, self.company = llm, company

    def rate(self, chunk: list[tuple[str, dict]]):
        listing = "\n".join(f"{k}: {h['title']}" for k, h in chunk)
        out = self.llm.json(f"""Rate each headline's likely effect on {self.company}'s stock.
sentiment: number from -1 (very negative) to +1 (very positive), 0 = neutral.
relevance: "high" if directly about {self.company}, "medium" if its sector, "low" otherwise.

{listing}

Reply as JSON: {{"ratings": [{{"id": "N1", "sentiment": 0.3, "relevance": "high"}}]}}""",
                            system=self.SYSTEM)
        chunk_by_id = dict(chunk)
        for r in (out.get("ratings") or []) if isinstance(out, dict) else []:
            h = chunk_by_id.get(str(r.get("id"))) if isinstance(r, dict) else None
            if h is None:
                continue
            try:
                h["sentiment"] = max(-1.0, min(1.0, float(r.get("sentiment"))))
            except (TypeError, ValueError):
                continue  # stays unrated, and is asked again below
            h["relevance"] = str(r.get("relevance", "low")).lower()

    def run(self, ev: Evidence, batch: int = 10, on_step=print):
        items = list(ev.headlines.items())
        for i in range(0, len(items), batch):
            on_step(f"Rating headlines {i + 1}-{min(i + batch, len(items))} of {len(items)}...")
            self.rate(items[i : i + batch])
        missed = [(k, h) for k, h in items if "sentiment" not in h]
        if missed:
            self.rate(missed[:batch])
        weights = {"high": 1.0, "medium": 0.5, "low": 0.2}
        rated = [h for h in ev.headlines.values() if "sentiment" in h]
        unrated = len(ev.headlines) - len(rated)
        if not rated:
            return {"weighted_sentiment": 0.0, "rated": 0, "unrated": unrated}
        # A story many outlets ran matters more than one that a single site ran, but 24 reports of one
        # event are not 24 events: 1 report counts 1, 2 count 2, 4 count 3, 8 count 4.
        w = [weights.get(h["relevance"], 0.2) * (1 + math.log2(1 + len(h.get("also", [])))) for h in rated]
        score = sum(h["sentiment"] * wi for h, wi in zip(rated, w)) / sum(w)
        return {"weighted_sentiment": round(score, 3), "rated": len(rated), "unrated": unrated,
                "positive": sum(h["sentiment"] > 0.15 for h in rated),
                "negative": sum(h["sentiment"] < -0.15 for h in rated),
                "dispersion": round(statistics.pstdev([h["sentiment"] for h in rated]), 3)}


class AnalystAgent:
    SYSTEM = ("You are an equity research analyst. Every key point MUST cite evidence IDs like N3 or Q:rsi_14. "
              "Never cite an ID that is not on the evidence board. Never invent numbers: copy each one, "
              "with its sign and unit, from the evidence you cite for it.")

    def __init__(self, llm: LLM, company: str):
        self.llm, self.company = llm, company

    def thesis(self, ev: Evidence, sent: dict) -> dict:
        return self.llm.json(f"""Company: {self.company}
Aggregate news sentiment: {json.dumps(sent)}

{ev.render()}

Form the most defensible near-term (1-4 weeks) view. Pick stance bullish, bearish or neutral.
Reply as JSON: {{"stance": "...", "thesis": "2-3 sentences",
 "key_points": ["point citing [N2] or [Q:return_20d_pct]", "..."], "risks": ["...", "..."]}}""",
                             system=self.SYSTEM)

    def rebut(self, ev: Evidence, thesis: dict, critique: dict) -> dict:
        return self.llm.json(f"""{ev.render()}

Your thesis: {json.dumps(thesis)}
The critic says: {json.dumps(critique)}

Respond honestly. Concede points that are right. You may change your stance.
Reply as JSON: {{"concessions": ["..."], "rebuttals": ["... citing evidence"],
 "revised_stance": "bullish|bearish|neutral", "revised_thesis": "..."}}""", system=self.SYSTEM)


class CriticAgent:
    SYSTEM = ("You are a ruthless but fair risk officer. Find weak reasoning, cherry-picked evidence, "
              "ignored contrary evidence and invented facts. Cite evidence IDs.")

    def __init__(self, llm: LLM):
        self.llm = llm

    def critique(self, ev: Evidence, thesis: dict, grounding: dict) -> dict:
        return self.llm.json(f"""{ev.render()}

Analyst thesis: {json.dumps(thesis)}
Automated citation check: {json.dumps(grounding)}

Attack the thesis. Reply as JSON: {{"objections": ["... citing evidence"],
 "ignored_evidence": ["N5", "..."], "strongest_counter_argument": "...", "missing_data": ["..."]}}""",
                             system=self.SYSTEM)


class JudgeAgent:
    SYSTEM = ("You are an impartial investment committee chair. Weigh arguments by evidence quality, "
              "not by confidence of tone. 'insufficient' is an acceptable verdict.")

    def __init__(self, llm: LLM):
        self.llm = llm

    def verdict(self, ev: Evidence, sent: dict, debate: list[dict]) -> dict:
        return self.llm.json(f"""{ev.render()}

Sentiment summary: {json.dumps(sent)}
Debate transcript: {json.dumps(debate)}

Reply as JSON: {{"verdict": "bullish|bearish|neutral|insufficient", "confidence": 0.0-1.0,
 "summary": "3-4 sentences", "winning_arguments": ["..."],
 "what_would_change_my_mind": ["..."]}}""", system=self.SYSTEM)


def stance(value, default: str = "neutral") -> str:
    """The model sometimes answers 'Bullish' or 'neutral to bearish'; keep the first known word."""
    found = [w for w in re.findall(r"[a-z]+", str(value).lower()) if w in STANCES]
    return found[0] if found else default


def brief(report: dict) -> dict:
    """The part of an audit worth showing to the next speaker."""
    return {"errors": [i["detail"] for i in hard_issues(report)],
            "points_without_citation": report["points_without_citation"]}


def correct(llm: LLM, system: str, ev: Evidence, content: dict, issues: list[dict]) -> dict:
    """Show a speaker what the audit found wrong in its own turn and ask for a corrected version."""
    listing = "\n".join(f"- {i['detail']} | in: {i['text']}" for i in issues)
    return llm.json(f"""{ev.render()}

You wrote: {json.dumps(content)}

A fact check found these errors:
{listing}

Correct them using only the evidence above. If a point falls apart once corrected, drop it.
Leave everything else as it is. Reply with the full corrected JSON, using the same keys.""", system=system)


# --------------------------------------------------------------------------- #
class WarRoom:
    def __init__(self, llm: LLM, company: str, ticker: str, rounds: int = 1, out_dir: str = "briefings",
                 on_step=print, on_turn=None):
        """on_step(text) is told what is happening; on_turn(role, content, audit) gets each finished turn.
        The web app uses both to show the debate live."""
        self.on_step, self.on_turn = on_step, on_turn
        self.llm, self.company, self.ticker, self.rounds = llm, company, ticker, rounds
        self.out_dir = Path(out_dir)
        self.sentiment = SentimentAgent(llm, company)
        self.analyst = AnalystAgent(llm, company)
        self.critic = CriticAgent(llm)
        self.judge = JudgeAgent(llm)

    def _checked(self, role: str, agent, ev: Evidence, auditor: Auditor, content: dict) -> tuple[dict, dict]:
        """Audit one turn. If something is wrong, let the speaker correct it once, and keep the
        correction only if it has fewer errors than the draft."""
        report = audit_turn(auditor, role, content)
        first = hard_issues(report)
        if first:
            self.on_step(f"  audit: {len(first)} error(s) in {role}, asking for a correction...")
            fixed = correct(self.llm, agent.SYSTEM, ev, content, first)
            if isinstance(fixed, dict) and set(content) <= set(fixed):
                new_report = audit_turn(auditor, role, fixed)
                if len(hard_issues(new_report)) < len(first):
                    content, report = fixed, new_report
        report["errors_in_draft"] = first
        if self.on_turn:
            self.on_turn(role, content, report)
        return content, report

    def run(self, headlines: list[dict], prices, extra_facts: dict | None = None) -> Path:
        started = time.time()
        news = [h for h in headlines if is_news(h["title"])]
        stories = merge_stories(news, self.company)
        self.on_step(f"Scout: {len(headlines)} headlines -> {len(stories)} stories | Quant: {len(prices)} trading days")
        facts = price_facts(prices) | (extra_facts or {})
        ev = Evidence(stories, facts)

        sent = self.sentiment.run(ev, on_step=self.on_step)
        ev.facts |= {f"Q:news_{k}": sent[k] for k in ("weighted_sentiment", "positive", "negative") if k in sent}
        auditor = Auditor(ev.headlines, ev.facts, self.company, sent)

        self.on_step("Analyst forming thesis...")
        thesis, report = self._checked("analyst", self.analyst, ev, auditor, self.analyst.thesis(ev, sent))
        opening = stance(thesis.get("stance"))
        debate = [{"role": "analyst", "content": thesis, "grounding": report}]

        current, current_stance = thesis, opening
        for r in range(self.rounds):
            self.on_step(f"Round {r + 1}: critic attacking...")
            crit, report = self._checked("critic", self.critic, ev, auditor,
                                         self.critic.critique(ev, current, brief(debate[-1]["grounding"])))
            debate.append({"role": "critic", "content": crit, "grounding": report})
            self.on_step(f"Round {r + 1}: analyst rebutting...")
            reb, report = self._checked("analyst_rebuttal", self.analyst, ev, auditor,
                                        self.analyst.rebut(ev, current, crit))
            debate.append({"role": "analyst_rebuttal", "content": reb, "grounding": report})
            current_stance = stance(reb.get("revised_stance"), current_stance)
            current = {"stance": current_stance,
                       "thesis": reb.get("revised_thesis", current.get("thesis")),
                       "key_points": as_texts(reb.get("rebuttals"))}

        self.on_step("Judge deliberating...")
        transcript = [{**d, "grounding": brief(d["grounding"])} for d in debate]
        verdict, judge_report = self._checked("judge", self.judge, ev, auditor,
                                              self.judge.verdict(ev, sent, transcript))

        reports = [d["grounding"] for d in debate] + [judge_report]
        metrics = {"company": self.company, "llm_calls": self.llm.calls, "seconds": round(time.time() - started, 1),
                   "headlines": len(headlines), "not_news": len(headlines) - len(news), "stories": len(stories),
                   "opening_stance": opening, "final_stance": current_stance,
                   "analyst_changed_stance": opening != current_stance,
                   "weighted_sentiment": sent.get("weighted_sentiment"),
                   "numbers_checked": sum(r["numbers"] for r in reports),
                   "errors_in_drafts": sum(len(r["errors_in_draft"]) for r in reports),
                   "errors_left": sum(len(hard_issues(r)) for r in reports),
                   "invalid_citations": sorted({c for r in reports for c in r["invalid_citations"]})}
        return self._write(ev, facts, sent, debate, verdict, judge_report, metrics, prices)

    def _write(self, ev, facts, sent, debate, verdict, judge_report, metrics, prices) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe = re.sub(r"\W+", "_", self.ticker)
        path = self.out_dir / f"{safe}_{stamp}.md"

        def bullets(xs):
            return "\n".join(f"- {x}" for x in as_texts(xs)) or "- (none)"

        th = debate[0]["content"]
        md = [f"# War Room briefing: {self.company} ({self.ticker})",
              f"_{datetime.now():%d %b %Y %H:%M} · model {self.llm.model}_", "", DISCLAIMER, "",
              f"## Verdict: **{str(verdict.get('verdict', '?')).upper()}** "
              f"(confidence {verdict.get('confidence', '?')})", "", verdict.get("summary", ""), "",
              "**What would change the committee's mind:**", bullets(verdict.get("what_would_change_my_mind", [])), "",
              "## Price and market facts", "", "| Metric | Value |", "|---|---|"]
        md += [f"| {k} | {show(k, v)} |" for k, v in facts.items()]
        md += ["", f"## News sentiment: {sent.get('weighted_sentiment', 0):+.2f} (weighted)",
               f"{sent.get('positive', 0)} positive · {sent.get('negative', 0)} negative · "
               f"dispersion {sent.get('dispersion', 0)}", "",
               f"{metrics['headlines']} headlines, {metrics['not_news']} dropped as price or listing pages, "
               f"the rest merged into {metrics['stories']} stories.", "", "| ID | Headline | Similar reports | Sent. | Relevance |",
               "|---|---|---|---|---|"]
        for k, h in ev.headlines.items():
            md.append(f"| {k} | {h['title'].replace('|', '/')} | {len(h.get('also', []))} | "
                      f"{format(h['sentiment'], '+.1f') if 'sentiment' in h else 'unrated'} | {h.get('relevance', '')} |")
        md += ["", "## The debate", "",
               f"### Analyst opening: {str(th.get('stance', '?')).upper()}", th.get("thesis", ""), "",
               bullets(th.get("key_points", [])), "", "**Risks acknowledged:**", bullets(th.get("risks", []))]
        for d in debate[1:]:
            c = d["content"]
            if d["role"] == "critic":
                md += ["", "### Critic", f"**Strongest counter:** {c.get('strongest_counter_argument', '')}", "",
                       bullets(c.get("objections", [])), "", f"Ignored evidence: {c.get('ignored_evidence', [])}"]
            else:
                md += ["", f"### Analyst rebuttal: now {str(c.get('revised_stance', '?')).upper()}",
                       "**Concedes:**", bullets(c.get("concessions", [])), "", "**Rebuts:**", bullets(c.get("rebuttals", []))]
        md += ["", "## Evidence audit", "",
               "Checked in code: does each cited ID exist, and does each number match the evidence?", "",
               "| Speaker | Citations | Numbers | Errors in draft | Errors left | Points with no citation |",
               "|---|---|---|---|---|---|"]
        turns = [(d["role"], d["grounding"]) for d in debate] + [("judge", judge_report)]
        for role, g in turns:
            md.append(f"| {role} | {g['citations']} | {g['numbers']} | {len(g['errors_in_draft'])} | "
                      f"{len(hard_issues(g))} | {g['points_without_citation']}/{g['points']} |")
        left = [f"⚠️ {role}: {i['detail']}, in \"{i['text']}\"" for role, g in turns for i in hard_issues(g)]
        hints = []
        for role, g in turns:
            ids = {i["detail"].split()[0] for i in g["issues"] if i["kind"] == "off_topic"}
            if ids:
                hints.append(f"{role} cites {', '.join(sorted(ids, key=lambda c: int(c[1:])))} for a point that "
                             "shares no word with those headlines")
        md += ["", "**Errors left after correction:**", bullets(left)]
        if hints:
            md += ["", "**Citations worth checking by hand:**", bullets(hints)]
        md += ["", "## Run metrics", "```json", json.dumps(metrics, indent=2), "```"]
        path.write_text("\n".join(md), encoding="utf-8")
        path.with_suffix(".json").write_text(json.dumps(
            {"meta": {"company": self.company, "ticker": self.ticker, "model": self.llm.model, "rounds": self.rounds,
                      "created": datetime.now().isoformat(timespec="seconds")},
             "closes": {str(d.date()): round(float(c), 2) for d, c in prices["Close"].items()},
             "facts": {k[2:]: v for k, v in ev.facts.items()}, "sentiment": sent, "headlines": ev.headlines, "debate": debate,
             "verdict": verdict, "judge_grounding": judge_report, "metrics": metrics}, indent=2, default=str), encoding="utf-8")
        return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ticker", default="RELIANCE.NS", help="Yahoo symbol, e.g. TCS.NS, INFY.NS, AAPL")
    ap.add_argument("--query", default=None, help="News search text (default: company name or ticker)")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--rounds", type=int, default=1, help="critic/rebuttal rounds")
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-nse", action="store_true", help="skip NSE's own data (only used for .NS tickers)")
    ap.add_argument("--offline", action="store_true", help="use bundled fictional data, no internet")
    args = ap.parse_args()

    llm = LLM(args.model)
    if args.offline:
        company, ticker = "Ashoka Motors (fictional)", "ASHOKA.DEMO"
        headlines, prices, extra = offline_news(), offline_prices(), {}
    else:
        ticker = args.ticker
        company = args.query or ticker.split(".")[0]
        headlines = fetch_news(company, days=args.days)
        prices = fetch_prices(ticker)
        extra = {} if args.no_nse else nse_facts(ticker)
        if not headlines:
            raise SystemExit(f"No headlines for {company!r} in the last {args.days} days. Try --query.")
    path = WarRoom(llm, company, ticker, rounds=args.rounds).run(headlines, prices, extra)
    print(f"\nBriefing: {path}")


if __name__ == "__main__":
    main()
