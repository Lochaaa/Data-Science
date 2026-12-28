"""Evidence audit: does each citation exist, and do the numbers match what is cited?

Checking only that a cited ID exists is not enough. In a real run the model wrote
"a 1-day return of 13% (Q:return_1d_pct)" when the fact was 0.13%. The ID was real, so the
old audit passed it. Here every number is compared with the evidence, in plain code.

Kinds of issue:
  invalid_id     the cited ID is not on the evidence board
  wrong_number   the number matches nothing on the board
  wrong_trend    says the price is above/below a moving average, or claims a golden cross, when it is not so;
                 or says it beat/trailed the Nifty 50 when it did the opposite,
                 or calls the stock oversold/overbought when its RSI is between 30 and 70
  miscited       the number is on the board, but not in the evidence this point cites
  lost_sign      a negative figure is written as if it were positive
  off_topic      the cited headline shares no word with the point (a hint, not proof)
"""
from __future__ import annotations

import re

from stories import content_words, name_words

CITE_RE = re.compile(r"\b(N\d+|Q:[a-z0-9_]+)\b")
FALSE = ("invalid_id", "wrong_number", "lost_sign", "wrong_trend")  # the statement is untrue
HARD = FALSE + ("miscited",)  # everything a speaker is asked to correct

MONTHS = ("jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|"
          "oct(?:ober)?|nov(?:ember)?|dec(?:ember)?")
# Numbers that name a period, a date or a product rather than state a measurement.
NOT_A_CLAIM = re.compile(
    rf"\b\d+(?:(?:\s*(?:-|to|and|or|,)\s*)+\d+)*[\s-]*(?:trading[\s-])?(?:day|week|month|year|session|hour|minute)s?\b"
    rf"|(?<![\d.,])\d+[dwy]\b"  # 5d, 1y
    rf"|\b\d{{1,2}}\s+(?:{MONTHS})\b|\b(?:{MONTHS})\s+\d{{1,2}}\b(?![.%])"
    rf"|\b\d{{4}}-\d\d-\d\d\b|\bNifty\s?(?:Next\s?)?\d+\b"
    rf"|\bFY\s?'?\d+|\b(?:19|20)\d\d\b(?!\s*%)|\bH-?1B\b|\bRSI\s*\(?14\)?", re.I)
NUM_RE = re.compile(r"(?<![\w.])([-+−–]?)\s?(?:₹|\$|€|Rs\.?\s?)?(\d[\d,]*(?:\.\d+)?)(\s*(?:%|per\s?cent\b|pc\b|pct\b))?(?![\w]*_)", re.I)
DOWN = re.compile(r"fall|fell|drop|declin|down|loss|lost|losing|negative|below|drawdown|underperform|lower|slid|slump"
                  r"|weak|bearish|correct|decreas|lag|trail|behind|plung|pullback|off its|from its (?:1-year |52-week )?(?:high|peak)", re.I)

# "below both its 50-day and 200-day moving averages": which side, then which averages.
SIDE = re.compile(r"\b(above|below)\b((?:(?!\babove\b|\bbelow\b)[^.;]){0,70}?(?:moving averages?|\bSMAs?\b|\bDMAs?\b))", re.I)
HYPOTHETICAL = re.compile(r"\b(?:if|unless|until|not|break\w*|mov(?:e|es|ing)|climb\w*|clos(?:e|es|ing)|rise\w*|return to|"
                          r"back|sustained|crossing|crosses|should|would|were)\b[^.;]{0,30}$", re.I)
NO_CROSS = re.compile(r"\b(?:no|not|lack\w*|absen\w*|without|missing|never|yet to)\b[^.;]{0,40}$", re.I)


def trend_claims(text: str) -> list[tuple[str, bool, str]]:
    """(fact name, claimed value, wording) for statements about moving averages."""
    text = CITE_RE.sub(" ", text)
    out = []
    for m in SIDE.finditer(text):
        if HYPOTHETICAL.search(text[: m.start()]):
            continue
        for days in re.findall(r"\b(50|200)\b", m.group(2)):
            out.append((f"Q:above_sma_{days}", m.group(1).lower() == "above", m.group(0)))
    for m in re.finditer(r"golden cross(?!\s*(?:is|=|:)?\s*false)", text, re.I):
        if not re.search(r"\b(?:if|until|unless|potential|possible|would|await\w*)\b[^.;]{0,30}$", text[: m.start()], re.I):
            out.append(("Q:golden_cross", not NO_CROSS.search(text[: m.start()]), m.group(0)))
    return out


PERFORM = re.compile(r"\b(out|under)-?perform\w*", re.I)
PERIODS = {"Q:vs_nifty50_1m": r"(?:past|last|1|one|a)[\s-]month\b|\b20[\s-](?:trading[\s-])?days?\b",
           "Q:vs_nifty50_6m": r"\b(?:six|6)[\s-]months?\b"}


def index_claims(text: str) -> list[tuple[str, bool, str]]:
    """(fact name, claims to be ahead, wording) for "it outperformed the Nifty 50 over the past month" and the like."""
    out = []
    for sentence in re.split(r"(?<=[.;])\s", CITE_RE.sub(" ", text)):
        verbs = list(PERFORM.finditer(sentence))
        if not re.search(r"nifty 50|\bindex\b|broader market", sentence, re.I) or re.search(r"incorrect|wrong", sentence, re.I):
            continue
        for i, m in enumerate(verbs):
            if HYPOTHETICAL.search(sentence[: m.start()]):
                continue
            stop = verbs[i + 1].start() if i + 1 < len(verbs) else len(sentence)
            after = re.split(r",|\bbut\b|\bwhile\b|\bdespite\b", sentence[m.end(): stop])[0]
            named = [f for f, p in PERIODS.items() if re.search(p, after, re.I)]
            if not named and m.group(0).lower().endswith("ed"):  # "over the past six months, where the stock outperformed": the last period before it
                start = verbs[i - 1].end() if i else 0
                before = [(x.end(), f) for f, p in PERIODS.items() for x in re.finditer(p, sentence[start: m.start()], re.I)]
                named = [max(before)[1]] if before else []
            out += [(f, m.group(1).lower() == "out", sentence[m.start(): m.end()] + after) for f in named]
    return out


RSI_CLAIM = re.compile(r"\bover(sold|bought)\b", re.I)
# "not oversold", "nearing oversold levels", "moving into overbought territory", "neutral to moderately overbought"
RSI_HEDGE = re.compile(r"\b(?:not|n't|neither|nor|never|no longer|without|near\w*|close to|closer|approach\w*|toward\w*|neutral|"
                       r"moderate\w*|slightly|into|from|below|above|if|unless|until|when|historically|incorrect\w*)\b[^.;]{0,60}$", re.I)
# The critic repeating what the analyst said is not making the claim itself.
QUOTED = re.compile(r"\b(?:thesis|analyst)\b.{0,40}\b(?:mention|cite|claim|suggest|state|interpret|rel(?:y|ies)|use)", re.I)


def rsi_claims(text: str) -> list[tuple[str, str]]:
    """("sold" or "bought", sentence) for each statement that the stock is oversold or overbought now."""
    out = []
    for sentence in re.split(r"(?<=[.;])\s", CITE_RE.sub(" ", text)):
        if not QUOTED.search(sentence):
            out += [(m.group(1).lower(), m.group(0)) for m in RSI_CLAIM.finditer(sentence)
                    if not RSI_HEDGE.search(sentence[: m.start()])]
    return out


# "Rs 4.79 crore" and "47.9 million rupees" are the same amount.
UNITS = {"lakh crore": 1e12, "trillion": 1e12, "billion": 1e9, "bn": 1e9, "crore": 1e7, "cr": 1e7, "million": 1e6, "mn": 1e6,
         "lakh": 1e5, "lac": 1e5, "thousand": 1e3}
AMOUNT = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(?:(" + "|".join(UNITS) + r")s?\b)?", re.I)


def amounts(text: str) -> list[tuple[float, int, float]]:
    """(value, decimals, size of its unit) for each number; the unit is 1 when none is written."""
    found = [(digits.rstrip(",").replace(",", ""), unit) for digits, unit in AMOUNT.findall(text)]
    return [(float(d), len(d.partition(".")[2]), UNITS.get(unit.lower(), 1)) for d, unit in found]


RSI_LEVELS = {20, 30, 40, 50, 60, 70, 80}  # textbook bands ("above the neutral 50"), not data about this stock


def numbers(text: str) -> list[tuple[str, float, int, bool]]:
    """(sign, value, decimals, is_percent) for each measurement in `text`."""
    text = NOT_A_CLAIM.sub(" ", CITE_RE.sub(" ", text))
    out = []
    for sign, digits, pct in NUM_RE.findall(text):
        digits = digits.rstrip(",").replace(",", "")
        out.append(("-" if sign in "-−–" and sign else sign, float(digits),
                    len(digits.partition(".")[2]), bool(pct)))
    return out


def _fact_numbers(name: str, value) -> list[tuple[float, bool]]:
    if name == "Q:corporate_actions_1y":  # text such as "Dividend - Rs 6 Per Share (ex-date 05 Jun 2026)"
        return [(v, pct) for _, v, _, pct in numbers(str(value))]
    if name.startswith("Q:vs_nifty50_"):  # two returns, then the gap: "12.2 points" and "12.2%" are both used for it
        found = [(-v if sign == "-" else v, pct) for sign, v, _, pct in numbers(str(value))]
        return found + [(v, True) for v, pct in found if not pct]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return []
    if name.endswith("_pct"):
        return [(value, True)]
    if name == "Q:volume_5d_vs_60d_avg":  # 0.49 may fairly be written "49% of" or "51% below" average
        return [(value, False), (value * 100, True), (abs(1 - value) * 100, True)]
    return [(value, False), (value, True)] if name == "Q:rsi_14" else [(value, False)]


def _headline_numbers(h: dict) -> list[tuple[float, bool]]:
    titles = [h["title"]] + [a["title"] for a in h.get("also", [])]
    return [(v, pct) for t in titles for _, v, _, pct in numbers(t)]


def _matches(value: float, decimals: int, pct: bool, pool) -> float | None:
    """The first evidence number that rounds to `value` at the precision it was written with."""
    for source, source_pct in pool:
        if pct == source_pct and abs(abs(source) - value) <= 0.5 * 10 ** -decimals + 1e-9:
            return source
    return None


class Auditor:
    def __init__(self, headlines: dict, facts: dict, company: str = "", sentiment: dict | None = None):
        self.headlines, self.facts = headlines, facts
        self.ids = set(headlines) | set(facts)
        self.ignore = name_words(company)
        self.pools = {k: _fact_numbers(k, v) for k, v in facts.items()}
        self.pools |= {k: _headline_numbers(h) for k, h in headlines.items()}
        self.amounts = {k: [v * unit for t in [h["title"]] + [a["title"] for a in h.get("also", [])]
                            for v, _, unit in amounts(t)] for k, h in headlines.items()}
        self.board = [n for pool in self.pools.values() for n in pool]
        self.gaps = {v for k in facts if k.startswith("Q:vs_nifty50_") for v, pct in self.pools[k] if not pct}
        # The agents also see the aggregate sentiment, so quoting it is fair.
        self.shared = [(v, False) for v in (sentiment or {}).values() if isinstance(v, (int, float))]
        self.shared += [(h["sentiment"], False) for h in headlines.values() if "sentiment" in h]

    def _same_amount(self, value: float, decimals: int, units: set, ids) -> bool:
        """Is this number, with the unit written after it, in one of these headlines in another unit?
        Cut-off digits pass as well as rounded ones: Rs. 47,91,995 is written both 47.91 and 47.92 lakh."""
        return any(abs(v - value * unit) <= 10 ** -decimals * unit
                   for unit in units if unit > 1 for c in ids for v in self.amounts.get(c, []))

    def check(self, text: str) -> list[dict]:
        cited = list(dict.fromkeys(CITE_RE.findall(text)))
        issues = [{"kind": "invalid_id", "detail": f"{c} is not on the evidence board"}
                  for c in cited if c not in self.ids]
        pool = [n for c in cited for n in self.pools.get(c, [])]
        units: dict = {}
        for value, decimals, unit in amounts(text):
            units.setdefault((value, decimals), set()).add(unit)
        for sign, value, decimals, pct in numbers(text):
            if value in RSI_LEVELS and not pct and re.search(r"\bRSI\b|relative strength", text, re.I):
                continue
            shown = f"{value:.{decimals}f}{'%' if pct else ''}"
            source = _matches(value, decimals, pct, pool)
            unit = set() if pct else units.get((value, decimals), set())
            if source is None and self._same_amount(value, decimals, unit, cited):
                continue
            if source is None and _matches(value, decimals, pct, self.shared) is None:
                elsewhere = _matches(value, decimals, pct, self.board)
                if elsewhere is None and not self._same_amount(value, decimals, unit, self.headlines):
                    seen = ", ".join(f"{c} = {self.facts[c]}" for c in cited if c in self.facts)
                    issues.append({"kind": "wrong_number", "detail": f"{shown} matches no evidence"
                                                                     + (f" (cited: {seen})" if seen else "")})
                elif cited:
                    issues.append({"kind": "miscited", "detail": f"{shown} is not in the evidence this point cites"})
                source = elsewhere
            if source is not None and source < 0 and (pct or source in self.gaps) and sign != "-" and not DOWN.search(text):
                issues.append({"kind": "lost_sign", "detail": f"{shown} is really {source:.2f}{'%' if pct else ''}"})
        for name, claimed, wording in trend_claims(text):
            if name in self.facts and self.facts[name] is not None and bool(self.facts[name]) != claimed:
                issues.append({"kind": "wrong_trend", "detail": f"\"{wording}\" is false: {name} = {self.facts[name]}"})
        for name, ahead, wording in index_claims(text):
            gap = next((v for v, pct in self.pools.get(name, []) if not pct), 0)
            if gap and (gap > 0) != ahead:
                issues.append({"kind": "wrong_trend", "detail": f"\"{wording.strip()}\" is false: {self.facts[name]}"})
        rsi = self.facts.get("Q:rsi_14")
        if rsi is not None:
            for side, wording in rsi_claims(text):
                if (rsi >= 31 if side == "sold" else rsi <= 69):  # one point of slack: 30.8 is a fair "oversold"
                    limit = "below 30" if side == "sold" else "above 70"
                    issues.append({"kind": "wrong_trend", "detail": f"\"{wording}\" is false: the RSI is {rsi}, and {wording.lower()} means {limit}"})
        words = content_words(CITE_RE.sub(" ", text), self.ignore)
        for c in cited:
            if c in self.headlines:
                h = self.headlines[c]
                titles = " ".join([h["title"]] + [a["title"] for a in h.get("also", [])])
                if not words & content_words(titles, self.ignore):
                    issues.append({"kind": "off_topic", "detail": f"{c} (\"{h['title'][:70]}\") shares no word with this point"})
        return issues

    def report(self, points: list[str], prose: list[str] = ()) -> dict:
        """Audit cited points plus free prose (which may state numbers but need not cite)."""
        issues = [{**i, "text": t} for t in [*points, *prose] for i in self.check(t)]
        return {
            "points": len(points),
            "points_without_citation": sum(not CITE_RE.search(p) for p in points),
            "citations": sum(len(CITE_RE.findall(t)) for t in [*points, *prose]),
            "numbers": sum(len(numbers(t)) for t in [*points, *prose]),
            "invalid_citations": sorted({c for t in [*points, *prose] for c in CITE_RE.findall(t) if c not in self.ids}),
            "issues": issues,
        }


def hard_issues(report: dict) -> list[dict]:
    """Issues that are wrong on their face. off_topic is only a hint, so it is left out."""
    return [i for i in report["issues"] if i["kind"] in HARD]


# What each speaker says: fields that must cite evidence, and fields that are free prose.
SPOKEN = {
    "analyst": (["key_points"], ["thesis", "risks"]),
    "critic": (["objections"], ["strongest_counter_argument"]),
    "analyst_rebuttal": (["rebuttals"], ["concessions", "revised_thesis"]),
    "judge": ([], ["summary", "winning_arguments"]),
}


def as_texts(value) -> list[str]:
    """Models sometimes return a string, or objects, where a list of strings was asked for."""
    if value is None or value == "":
        return []
    if isinstance(value, dict):
        value = [" ".join(str(v) for v in value.values())]
    if not isinstance(value, list):
        value = [value]
    return [" ".join(str(x) for x in v.values()) if isinstance(v, dict) else str(v) for v in value]


def audit_turn(auditor: Auditor, role: str, content: dict) -> dict:
    points, prose = SPOKEN[role]
    return auditor.report([t for f in points for t in as_texts(content.get(f))],
                          [t for f in prose for t in as_texts(content.get(f))])


def audit_run(run: dict, company: str) -> dict:
    """Audit a saved run (the .json next to a briefing), whichever version of the code made it."""
    auditor = Auditor(run["headlines"], {f"Q:{k}": v for k, v in run["facts"].items()}, company, run["sentiment"])
    turns = [(d["role"], d["content"]) for d in run["debate"] if d["role"] != "judge"] + [("judge", run["verdict"])]
    return {f"{i}_{role}": audit_turn(auditor, role, c) for i, (role, c) in enumerate(turns)}
