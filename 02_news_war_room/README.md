# Multi-Agent News War Room

Six agents analyse a stock together, and argue:

| Agent | Type | Job |
|---|---|---|
| Scout | code | Pulls recent headlines from Google News RSS |
| Quant | code | Returns, volatility, RSI, moving averages, drawdown, volume spikes (Yahoo Finance) |
| Sentiment | LLM | Scores every headline −1…+1 with relevance; relevance-weighted aggregate |
| Analyst | LLM | Writes a thesis; every point must cite evidence IDs (`N3`, `Q:rsi_14`) |
| Critic | LLM | Attacks the thesis: cherry-picking, ignored evidence, invented facts |
| Judge | LLM | Weighs both sides; may say "insufficient" |

A **grounding audit** checks every citation against the evidence board. Cited a headline that doesn't
exist? It's flagged in the briefing. That's the anti-hallucination layer, and a metric you can report.

> **Analysis and learning only. Not investment advice. It places no trades.**

## Run

```powershell
python war_room.py --offline                                   # fictional company, no internet
python war_room.py --ticker RELIANCE.NS --query "Reliance Industries"
python war_room.py --ticker TCS.NS --query "TCS Tata Consultancy" --rounds 2
python war_room.py --ticker INFY.NS --days 14 --model qwen2.5:7b
```

Output goes to `briefings/<TICKER>_<time>.md` (readable briefing) plus `.json` (everything, for analysis).

## Experiments to put in your README

- **Does the critic change minds?** Run 10 tickers; count `analyst_changed_stance`.
- **Grounding rate by model:** invalid citations per run, 7B vs 14B.
- **Sentiment vs next-week return:** save the weighted sentiment daily for a month, then correlate
  it with the following 5-day return. (Expect a weak signal. Reporting that honestly is a strong portfolio move.)
- **Debate rounds:** does `--rounds 2` change the verdict versus `--rounds 1`?

## Notes

- NSE tickers end in `.NS` (BSE: `.BO`). Yahoo data can lag or have gaps.
- Google News RSS needs no key, but it's unofficial and can change format; `data_sources.py` is the one place to fix.
