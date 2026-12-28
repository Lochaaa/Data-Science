"""The Quant agent: deterministic price statistics. No LLM involved, so these
numbers are ground truth the language agents must cite rather than invent."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close: pd.Series, n: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return float((100 - 100 / (1 + rs)).iloc[-1])


def price_facts(df: pd.DataFrame) -> dict:
    """Return a flat dict of named facts, each citable as Q:<name>."""
    c = df["Close"].astype(float)
    v = df["Volume"].astype(float)
    daily = c.pct_change().dropna()

    def ret(n):
        return float(c.iloc[-1] / c.iloc[-1 - n] - 1) if len(c) > n else float("nan")

    peak = c.cummax()
    facts = {
        "last_close": round(float(c.iloc[-1]), 2),
        "as_of": str(df.index[-1].date()),
        "return_1d_pct": round(ret(1) * 100, 2),
        "return_5d_pct": round(ret(5) * 100, 2),
        "return_20d_pct": round(ret(20) * 100, 2),
        "return_120d_pct": round(ret(120) * 100, 2),
        "volatility_20d_annual_pct": round(float(daily.tail(20).std() * np.sqrt(252) * 100), 2),
        "volatility_1y_annual_pct": round(float(daily.std() * np.sqrt(252) * 100), 2),
        "rsi_14": round(rsi(c), 1),
        "sma_50": round(float(c.tail(50).mean()), 2) if len(c) >= 50 else None,
        "sma_200": round(float(c.tail(200).mean()), 2) if len(c) >= 200 else None,
        "drawdown_from_1y_high_pct": round(float(c.iloc[-1] / peak.iloc[-1] - 1) * 100, 2),
        "volume_5d_vs_60d_avg": round(float(v.tail(5).mean() / v.tail(60).mean()), 2),
    }
    # A newly listed or rarely traded stock lacks some of these. Leave them out: "nan%" is not evidence.
    facts = {k: v for k, v in facts.items() if v is not None and not (isinstance(v, float) and not np.isfinite(v))}
    if "sma_50" in facts:
        facts["above_sma_50"] = facts["last_close"] > facts["sma_50"]
    if "sma_200" in facts:
        facts["above_sma_200"] = facts["last_close"] > facts["sma_200"]
        facts["golden_cross"] = facts["sma_50"] > facts["sma_200"]
    return facts
