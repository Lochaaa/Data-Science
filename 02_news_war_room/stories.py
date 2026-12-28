"""Merge headlines that report the same story, so one event covered by ten outlets
counts once in the sentiment score instead of ten times. Plain word overlap, no LLM."""
from __future__ import annotations

import re

STOP = set("""a an and are as at be by for from has have in is it its of on or over says see set sets than that the
their this to up was what when why will with after amid ahead check how india indian know list ltd limited more new
news rs share shares stock stocks today vs you your""".split())


def content_words(text: str, ignore: set[str] = frozenset()) -> set[str]:
    """Lower-case words and numbers that carry meaning. `ignore` holds the company's own name,
    which every headline contains and which therefore says nothing about the story."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    words = set()
    for w in re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+", text):
        if w in STOP or w in ignore or (len(w) < 2 and not w.isdigit()):
            continue
        words.add(w[:-1] if len(w) > 4 and w.endswith("s") else w)
    return words


def name_words(company: str) -> set[str]:
    words = set(re.findall(r"[^\W\d_]+", company.lower()))
    return words | {w[:-1] for w in words if w.endswith("s")}


def same_story(a: set[str], b: set[str]) -> bool:
    shared = len(a & b)
    return shared >= 3 and (shared / min(len(a), len(b)) >= 0.6 or shared / len(a | b) >= 0.4)


NOT_NEWS = re.compile(r"share price today|stock price live|stock price today|share price\s*-|stock price forecast|stock price, news|"
                      r"option(?:s)? chain|market cap\s*[–-]|interactive stock chart|seasonal returns|purchase info|insider ownership|company profile|"
                      r"index (?:price )?today|share price(?: live today)?$|stock/share price|share/stock price|target share price|"
                      r"share price, fundamentals|^compare with\b|yahoo finance$|^news by .* on tradingview|"
                      r"^second hand|\bimages \(|price, mileage", re.I)


def is_news(title: str) -> bool:
    """False for price-quote pages, used-car adverts and similar pages that Google News mixes in."""
    return not NOT_NEWS.search(title)


def names_company(title: str, company: str, ticker: str = "") -> bool:
    """Does the headline mention the company, by a word of its name or by its stock symbol?"""
    generic = {"limited", "ltd", "india", "industries", "company", "corporation", "healthcare", "energy", "finance", "of", "the", "and"}
    words = name_words(company)
    wanted = (words - generic or words) | {re.split(r"[.-]", ticker.lower())[0]}
    return bool(wanted & set(re.findall(r"[^\W_]+", title.lower())))


def merge_stories(headlines: list[dict], company: str) -> list[dict]:
    """Keep the first (newest) headline of each story and note who else ran it. A headline joins
    a story when it matches any headline already in it."""
    ignore = name_words(company)
    stories: list[tuple[list[set[str]], dict]] = []
    for h in headlines:
        words = content_words(h["title"], ignore)
        match = next((s for s in stories if any(same_story(words, w) for w in s[0])), None)
        if match:
            match[0].append(words)
            match[1]["also"].append({"title": h["title"], "source": h.get("source", "")})
        else:
            stories.append(([words], {**h, "also": []}))
    return [s for _, s in stories]
