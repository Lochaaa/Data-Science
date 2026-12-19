"""Multi-Agent News War Room.

Six agents argue about a stock so you don't have to trust a single model's take:

  Scout     -> pulls recent headlines            (code, no LLM)
  Quant     -> computes price/technical facts     (code, no LLM)
  Sentiment -> scores every headline              (LLM, batched)
  Analyst   -> writes a thesis citing evidence    (LLM)
  Critic    -> attacks the thesis                 (LLM)
  Judge     -> weighs both sides, gives a verdict (LLM)

Every claim must cite evidence IDs (N3 = headline 3, Q:rsi_14 = a quant fact).
A grounding checker flags citations that don't exist. That is the anti-hallucination layer.

ANALYSIS AND EDUCATION ONLY. Not investment advice. Places no trades.

    python war_room.py --ticker RELIANCE.NS --query "Reliance Industries"
    python war_room.py --offline          # no internet needed (fictional company)
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from datetime import datetime
from pathlib import Path

from data_sources import fetch_news, fetch_prices, offline_news, offline_prices
from llm import LLM
from quant import price_facts

DISCLAIMER = ("_This is an automated analysis for learning purposes. It is not investment advice, "
              "may be wrong, and should not be used to make trading decisions._")
CITE_RE = re.compile(r"\b(N\d+|Q:[a-z0-9_]+)\b")


# --------------------------------------------------------------------------- #
class Evidence:
    """Numbered evidence board shared by all agents."""

    def __init__(self, headlines: list[dict], facts: dict):
        self.headlines = {f"N{i+1}": h for i, h in enumerate(headlines)}
        self.facts = {f"Q:{k}": v for k, v in facts.items()}

    def ids(self) -> set[str]:
        return set(self.headlines) | set(self.facts)

    def render(self, with_sentiment: bool = True) -> str:
        lines = ["PRICE FACTS (computed, exact):"]
        lines += [f"  {k} = {v}" for k, v in self.facts.items()]
        lines.append("\nHEADLINES:")
        for k, h in self.headlines.items():
            s = ""
            if with_sentiment and "sentiment" in h:
                s = f"  [sentiment {h['sentiment']:+.1f}, {h.get('relevance', '?')} relevance]"
            lines.append(f"  {k}: {h['title']} ({h.get('source') or 'unknown'}){s}")
        return "\n".join(lines)


def check_grounding(text_fields: list[str], valid_ids: set[str]) -> dict:
    """Which citations are real, which are invented, and how many points cite nothing."""
    cited, uncited = [], 0
    for t in text_fields:
        found = CITE_RE.findall(t)
        cited += found
        if not found:
            uncited += 1
    invalid = sorted({c for c in cited if c not in valid_ids})
    return {"citations": len(cited), "invalid_citations": invalid,
            "points_without_citation": uncited, "points": len(text_fields)}


# --------------------------------------------------------------------------- #
class SentimentAgent:
    SYSTEM = "You are a financial news sentiment rater. Be calibrated; most headlines are mildly positive/negative."

    def __init__(self, llm: LLM, company: str):
        self.llm, self.company = llm, company

    def run(self, ev: Evidence, batch: int = 10):
        items = list(ev.headlines.items())
        for i in range(0, len(items), batch):
            chunk = items[i : i + batch]
            listing = "\n".join(f"{k}: {h['title']}" for k, h in chunk)
            out = self.llm.json(f"""Rate each headline's likely effect on {self.company}'s stock.
sentiment: number from -1 (very negative) to +1 (very positive), 0 = neutral.
relevance: "high" if directly about {self.company}, "medium" if its sector, "low" otherwise.

{listing}

Reply as JSON: {{"ratings": [{{"id": "N1", "sentiment": 0.3, "relevance": "high", "why": "short"}}]}}""",
                                system=self.SYSTEM)
            for r in out.get("ratings", []):
                h = ev.headlines.get(str(r.get("id")))
                if h is not None:
                    try:
                        h["sentiment"] = max(-1.0, min(1.0, float(r.get("sentiment", 0))))
                    except (TypeError, ValueError):
                        h["sentiment"] = 0.0
                    h["relevance"] = r.get("relevance", "low")
                    h["why"] = r.get("why", "")
        weights = {"high": 1.0, "medium": 0.5, "low": 0.2}
        rated = [h for h in ev.headlines.values() if "sentiment" in h]
        if not rated:
            return {"weighted_sentiment": 0.0, "rated": 0}
        w = [weights.get(h["relevance"], 0.2) for h in rated]
        score = sum(h["sentiment"] * wi for h, wi in zip(rated, w)) / sum(w)
        return {"weighted_sentiment": round(score, 3), "rated": len(rated),
                "positive": sum(h["sentiment"] > 0.15 for h in rated),
                "negative": sum(h["sentiment"] < -0.15 for h in rated),
                "dispersion": round(statistics.pstdev([h["sentiment"] for h in rated]), 3)}


class AnalystAgent:
    SYSTEM = ("You are an equity research analyst. Every key point MUST cite evidence IDs like N3 or Q:rsi_14. "
              "Never cite an ID that is not on the evidence board. Never invent numbers.")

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


# --------------------------------------------------------------------------- #
class WarRoom:
    def __init__(self, llm: LLM, company: str, ticker: str, rounds: int = 1, out_dir: str = "briefings"):
        self.llm, self.company, self.ticker, self.rounds = llm, company, ticker, rounds
        self.out_dir = Path(out_dir)
        self.sentiment = SentimentAgent(llm, company)
        self.analyst = AnalystAgent(llm, company)
        self.critic = CriticAgent(llm)
        self.judge = JudgeAgent(llm)

    def run(self, headlines: list[dict], prices) -> Path:
        print(f"Scout: {len(headlines)} headlines | Quant: {len(prices)} trading days")
        facts = price_facts(prices)
        ev = Evidence(headlines, facts)
        valid = ev.ids()

        print("Sentiment agent rating headlines...")
        sent = self.sentiment.run(ev)

        print("Analyst forming thesis...")
        thesis = self.analyst.thesis(ev, sent)
        g_thesis = check_grounding(thesis.get("key_points", []), valid)
        debate = [{"role": "analyst", "content": thesis, "grounding": g_thesis}]

        current = thesis
        for r in range(self.rounds):
            print(f"Round {r + 1}: critic attacking...")
            crit = self.critic.critique(ev, current, debate[-1].get("grounding", {}))
            g_crit = check_grounding(crit.get("objections", []), valid)
            debate.append({"role": "critic", "content": crit, "grounding": g_crit})
            print(f"Round {r + 1}: analyst rebutting...")
            reb = self.analyst.rebut(ev, current, crit)
            g_reb = check_grounding(reb.get("rebuttals", []), valid)
            debate.append({"role": "analyst_rebuttal", "content": reb, "grounding": g_reb})
            current = {"stance": reb.get("revised_stance", current.get("stance")),
                       "thesis": reb.get("revised_thesis", current.get("thesis")),
                       "key_points": reb.get("rebuttals", [])}

        print("Judge deliberating...")
        verdict = self.judge.verdict(ev, sent, debate)

        stance_changed = thesis.get("stance") != current.get("stance")
        all_invalid = sorted({c for d in debate for c in d["grounding"]["invalid_citations"]})
        metrics = {"llm_calls": self.llm.calls, "headlines": len(headlines),
                   "invalid_citations": all_invalid, "analyst_changed_stance": stance_changed,
                   "weighted_sentiment": sent.get("weighted_sentiment")}
        return self._write(ev, facts, sent, debate, verdict, metrics)

    def _write(self, ev, facts, sent, debate, verdict, metrics) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe = re.sub(r"\W+", "_", self.ticker)
        path = self.out_dir / f"{safe}_{stamp}.md"

        def bullets(xs):
            return "\n".join(f"- {x}" for x in xs) if xs else "- (none)"

        th = debate[0]["content"]
        md = [f"# War Room briefing: {self.company} ({self.ticker})",
              f"_{datetime.now():%d %b %Y %H:%M} · model {self.llm.model}_", "", DISCLAIMER, "",
              f"## Verdict: **{str(verdict.get('verdict', '?')).upper()}** "
              f"(confidence {verdict.get('confidence', '?')})", "", verdict.get("summary", ""), "",
              "**What would change the committee's mind:**", bullets(verdict.get("what_would_change_my_mind", [])), "",
              "## Price facts", "", "| Metric | Value |", "|---|---|"]
        md += [f"| {k} | {v} |" for k, v in facts.items()]
        md += ["", f"## News sentiment: {sent.get('weighted_sentiment', 0):+.2f} (weighted)",
               f"{sent.get('positive', 0)} positive · {sent.get('negative', 0)} negative · "
               f"dispersion {sent.get('dispersion', 0)}", "", "| ID | Headline | Sent. | Relevance |", "|---|---|---|---|"]
        for k, h in ev.headlines.items():
            md.append(f"| {k} | {h['title'].replace('|', '/')} | {h.get('sentiment', 0):+.1f} | {h.get('relevance', '')} |")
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
        md += ["", "## Grounding audit", "", "| Speaker | Citations | Invalid IDs | Points with no citation |", "|---|---|---|---|"]
        for d in debate:
            g = d["grounding"]
            md.append(f"| {d['role']} | {g['citations']} | {', '.join(g['invalid_citations']) or '-'} | "
                      f"{g['points_without_citation']}/{g['points']} |")
        md += ["", "## Run metrics", "```json", json.dumps(metrics, indent=2), "```"]
        path.write_text("\n".join(md), encoding="utf-8")
        path.with_suffix(".json").write_text(json.dumps(
            {"facts": facts, "sentiment": sent, "headlines": ev.headlines, "debate": debate,
             "verdict": verdict, "metrics": metrics}, indent=2, default=str), encoding="utf-8")
        return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ticker", default="RELIANCE.NS", help="Yahoo symbol, e.g. TCS.NS, INFY.NS, AAPL")
    ap.add_argument("--query", default=None, help="News search text (default: company name or ticker)")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--rounds", type=int, default=1, help="critic/rebuttal rounds")
    ap.add_argument("--model", default=None)
    ap.add_argument("--offline", action="store_true", help="use bundled fictional data, no internet")
    args = ap.parse_args()

    llm = LLM(args.model)
    if args.offline:
        company, ticker = "Ashoka Motors (fictional)", "ASHOKA.DEMO"
        headlines, prices = offline_news(), offline_prices()
    else:
        ticker = args.ticker
        company = args.query or ticker.split(".")[0]
        headlines = fetch_news(company, days=args.days)
        prices = fetch_prices(ticker)
        if not headlines:
            raise SystemExit(f"No headlines for {company!r} in the last {args.days} days. Try --query.")
    path = WarRoom(llm, company, ticker, rounds=args.rounds).run(headlines, prices)
    print(f"\nBriefing: {path}")


if __name__ == "__main__":
    main()
