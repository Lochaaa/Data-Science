"""Data feeds for the war room: news headlines and daily prices.

Live mode:   Google News RSS (no key) + Yahoo Finance via yfinance (no key).
Offline mode: bundled sample headlines + a synthetic price series, so the whole
pipeline runs with no internet (handy for demos, tests, and flaky Wi-Fi).
"""
from __future__ import annotations

import html
import json
import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).parent


def fetch_news(query: str, days: int = 7, limit: int = 40, region: str = "IN") -> list[dict]:
    """Headlines from Google News RSS for `query`, newest first, de-duplicated."""
    q = urllib.parse.quote(f"{query} when:{days}d")
    url = f"https://news.google.com/rss/search?q={q}&hl=en-{region}&gl={region}&ceid={region}:en"
    r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0 (news-war-room demo)"})
    r.raise_for_status()
    root = ET.fromstring(r.content)
    items, seen = [], set()
    for it in root.iter("item"):
        title = html.unescape(it.findtext("title", "")).strip()
        source = it.findtext("source", "") or ""
        # Google appends " - Publisher" to titles; strip it for cleaner dedupe.
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3]
        key = re.sub(r"\W+", " ", title.lower()).strip()[:80]
        if not title or key in seen:
            continue
        seen.add(key)
        try:
            published = parsedate_to_datetime(it.findtext("pubDate", "")).astimezone(timezone.utc)
        except (TypeError, ValueError):
            published = None
        items.append({"title": title, "source": source, "link": it.findtext("link", ""),
                      "published": published.isoformat() if published else None})
    items.sort(key=lambda x: x["published"] or "", reverse=True)
    return items[:limit]


def fetch_prices(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Daily OHLCV from Yahoo Finance. Indian stocks: RELIANCE.NS, TCS.NS, INFY.NS ..."""
    try:
        import yfinance as yf
    except ImportError as e:
        raise RuntimeError("pip install yfinance  (or run with --offline)") from e
    df = yf.download(ticker, period=period, interval="1d", progress=False, auto_adjust=True)
    if ticker.upper().endswith(".NS") and (df is None or len(df) < 20):
        # Yahoo keeps only the last day for NSE's small-company (SME) stocks. NSE itself has the full year.
        from nse_mcp import NSEError, nse_prices
        try:
            better = nse_prices(ticker)
            if df is None or len(better) > len(df):
                return better
        except (NSEError, KeyError, TypeError, ValueError):
            pass  # keep whatever Yahoo gave
    if df is None or df.empty:
        raise RuntimeError(f"No price data for {ticker!r}. Check the symbol (NSE stocks end in .NS).")
    if isinstance(df.columns, pd.MultiIndex):  # newer yfinance returns (field, ticker)
        df.columns = df.columns.get_level_values(0)
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def nse_stocks(max_age_days: int = 7) -> dict[str, str]:
    """Every NSE-listed company Yahoo has prices for: {ticker: company name}, about 3,600 including small (SME) firms.

    The list is kept in .cache/ for a week, and an old copy is used if Yahoo can't be reached."""
    cache = HERE / ".cache" / "nse_stocks.json"
    if cache.exists() and datetime.now().timestamp() - cache.stat().st_mtime < max_age_days * 86400:
        return json.loads(cache.read_text(encoding="utf-8"))
    try:
        import yfinance as yf
        query, stocks, offset, total = yf.EquityQuery("eq", ["exchange", "NSI"]), {}, 0, 1
        while offset < total:
            page = yf.screen(query, offset=offset, size=250, sortField="ticker", sortAsc=True)
            total = page["total"]
            for q in page["quotes"]:
                name = q.get("longName") or q.get("shortName")
                if name and not q["symbol"].endswith("-BL.NS"):  # no name: test symbols; -BL: block-deal duplicates
                    stocks[q["symbol"]] = re.sub(r"[\s,]+(?:L(?:i(?:m(?:i(?:t(?:ed?)?)?)?)?)?|Ltd\.?)$", "", name.strip(), flags=re.I)
            offset += 250
        if not stocks:
            raise ValueError("empty list")
    except Exception:  # any failure here should cost the long list, not the app
        return json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps(stocks, ensure_ascii=False), encoding="utf-8")
    return stocks


# ---- offline fallbacks ------------------------------------------------------
def offline_news() -> list[dict]:
    return json.loads((HERE / "sample_data" / "offline_news.json").read_text(encoding="utf-8"))


def offline_prices(days: int = 260, seed: int = 7) -> pd.DataFrame:
    """Synthetic random-walk prices with a late sell-off, for demos only."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0006, 0.014, days)
    rets[-15:] -= 0.006  # recent weakness so the debate has something to chew on
    close = 2500 * np.exp(np.cumsum(rets))
    idx = pd.bdate_range(end=datetime.now().date() - timedelta(days=1), periods=days)
    vol = rng.integers(3_000_000, 9_000_000, days).astype(float)
    vol[-5:] *= 1.8
    return pd.DataFrame({"Open": close * (1 - rng.normal(0, 0.003, days)), "High": close * 1.01,
                         "Low": close * 0.99, "Close": close, "Volume": vol}, index=idx)
