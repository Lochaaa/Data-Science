"""Extra facts for NSE stocks from the exchange's own MCP server (free, no key).

https://www.nseindia.com/nse-mcp describes it. MCP is the protocol AI apps use to call outside tools,
but nothing about it needs an AI app: it is JSON over HTTP, so plain `requests` is enough.

Here code picks the tools and their inputs, not the model, so every run gets the same facts, and
the audit can check what the agents say about them. NSE allows informational, non-commercial use and no
redistribution, so keep briefings that contain its numbers on your own PC.
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta

import pandas as pd
import requests

URL = "https://mcp.nseindia.in/bhavcopy/cm/mcp"  # end-of-day data


class NSEError(RuntimeError):
    pass


class NSEClient:
    def __init__(self, url: str = URL, timeout: int = 15):
        self.url, self.timeout, self.calls = url, timeout, 0
        self.http = requests.Session()
        self.http.headers.update({"Accept": "application/json, text/event-stream"})
        self._send("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                  "clientInfo": {"name": "news-war-room", "version": "1.0"}})
        self._send("notifications/initialized", reply=False)

    def _send(self, method: str, params: dict | None = None, reply: bool = True) -> dict:
        body = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if reply:
            self.calls += 1
            body["id"] = self.calls
        try:
            r = self.http.post(self.url, json=body, timeout=self.timeout)
            r.raise_for_status()
            if "Mcp-Session-Id" in r.headers:
                self.http.headers["Mcp-Session-Id"] = r.headers["Mcp-Session-Id"]
            if not reply:
                return {}
            r.encoding = "utf-8"
            lines = [ln[5:] for ln in r.text.splitlines() if ln.startswith("data:")] or [r.text]
            answer = next(m for m in map(json.loads, lines) if m.get("id") == body["id"])
        except (requests.RequestException, ValueError, StopIteration, AttributeError) as e:
            raise NSEError(f"no usable answer ({e.__class__.__name__})") from e
        if "result" not in answer:
            raise NSEError(str(answer.get("error"))[:200])
        return answer["result"]

    def tool(self, name: str, **arguments) -> dict:
        """Call one tool and return the JSON it answers with."""
        result = self._send("tools/call", {"name": name, "arguments": arguments})
        try:
            if result.get("isError"):
                raise NSEError(f"{name} failed")
            return json.loads(result["content"][0]["text"])
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise NSEError(f"{name} gave an unexpected answer") from e


def nse_symbol(ticker: str) -> str:
    return re.sub(r"-(SM|ST|BE|BZ|RR|IV)$", "", ticker.upper().removesuffix(".NS"))  # Yahoo adds the series


def nse_prices(ticker: str, client: NSEClient | None = None) -> pd.DataFrame:
    """One year of daily prices from NSE, adjusted here for splits and bonus shares (NSE's are not)."""
    client, symbol = client or NSEClient(), nse_symbol(ticker)
    rows, end, start = [], date.today(), date.today() - timedelta(days=365)
    for _ in range(5):  # at most 3 months come back per call
        chunk = client.tool("get_stock_history", symbol=symbol, months=3, endDate=str(end))
        rows += chunk.get("data") or []
        if not chunk.get("data") or not chunk.get("next_end_date"):
            break
        end = date.fromisoformat(chunk["next_end_date"])
        if end < start:
            break
    if not rows:
        raise NSEError(f"no prices for {symbol}")
    df = pd.DataFrame(rows).drop_duplicates("date")
    df.index = pd.to_datetime(df["date"])
    df = df.sort_index()[["open", "high", "low", "close", "volume"]].astype(float)
    df.columns = ["Open", "High", "Low", "Close", "Volume"]
    df = df[df.index >= pd.Timestamp(start)]
    for a in client.tool("get_corporate_actions", symbol=symbol, fromDate=str(start))["actions"]:
        factor, before = float(a.get("adjustmentFactor") or 1), df.index < pd.Timestamp(a["exDate"])
        df.loc[before, ["Open", "High", "Low", "Close"]] *= factor
        df.loc[before, "Volume"] /= factor
    return df


def nse_facts(ticker: str, on_step=print, client: NSEClient | None = None) -> dict:
    """Named facts for a Yahoo ticker ending in .NS, or {} for other tickers or when NSE can't be reached."""
    if not ticker.upper().endswith(".NS"):
        return {}
    symbol = nse_symbol(ticker)
    facts, failed = {}, []
    try:
        client = client or NSEClient()
    except NSEError as e:
        on_step(f"NSE: {e}. Continuing without its data.")
        return {}

    def versus_index(months):
        d = client.tool("get_stock_vs_index", symbol=symbol, indexName="Nifty 50", months=months)
        gap = d["outperformance_pct_points"]
        # One sentence, not three facts: given the index's return on its own, the model took it for the stock's.
        out = {f"vs_nifty50_{months}m": f"the stock returned {d['stock']['return_pct']:+.2f}%, the Nifty 50 returned "
                                        f"{d['index']['return_pct']:+.2f}%, so the stock is {'behind' if gap < 0 else 'ahead'}: "
                                        f"{gap:+.2f} percentage points"}
        return out | ({"beta_6m": d["beta"]} if months == 6 and "beta" in d else {})

    def mood():
        d = client.tool("get_market_mood")
        return {"nifty50_return_1d_pct": d["benchmarks"]["Nifty 50"]["change_pct"],
                "nse_stocks_up_today_pct": d["stock_breadth"]["up_pct"],
                "india_vix": d["india_vix"]["level"]}

    def actions():
        today = date.today()
        d = client.tool("get_corporate_actions", symbol=symbol, fromDate=str(today - timedelta(days=365)),
                        toDate=str(today + timedelta(days=60)))
        latest = sorted(d["actions"], key=lambda a: a["exDate"])[-3:]
        text = "; ".join(f"{str(a['purpose'])[:80]} (ex-date {datetime.fromisoformat(a['exDate']):%d %b %Y})" for a in latest)
        return {"corporate_actions_1y": text} if text else {}

    for label, step in (("1-month comparison", lambda: versus_index(1)), ("6-month comparison", lambda: versus_index(6)),
                        ("market mood", mood), ("corporate actions", actions)):
        try:
            facts |= step()
        except (NSEError, KeyError, TypeError, ValueError):
            failed.append(label)
    on_step(f"NSE: {len(facts)} extra facts" + (f" (no {', '.join(failed)})" if failed else ""))
    return facts
