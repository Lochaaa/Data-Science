# Multi-Agent News War Room

Six agents analyse a stock together, and argue:

| Agent | Type | Job |
|---|---|---|
| Scout | code | Pulls recent headlines from Google News RSS, drops price-quote and used-car pages, merges repeated stories |
| Quant | code | Returns, volatility, RSI, moving averages, drawdown, volume spikes (Yahoo Finance) |
| Sentiment | LLM | Scores every headline −1…+1 with relevance; relevance-weighted aggregate |
| Analyst | LLM | Writes a thesis; every point must cite evidence IDs (`N3`, `Q:rsi_14`) |
| Critic | LLM | Attacks the thesis: cherry-picking, ignored evidence, invented facts |
| Judge | LLM | Weighs both sides; may say "insufficient" |

An **evidence audit** ([audit.py](audit.py), plain code, no LLM) checks what each speaker says:

- Does every cited ID exist?
- Does every number match the evidence cited for it, at the precision it was written with?
- Is the price really above or below the moving average the speaker names? Is there really a golden cross?

A speaker whose turn fails is shown its errors and gets one chance to correct them. Whatever is still wrong is
listed in the briefing.

> **Analysis and learning only. Not investment advice. It places no trades.**

## Run

In the browser: pick a stock, watch the agents argue live, then read the verdict, the headlines, the price chart
and the fact check. Earlier briefings can be reopened. Start the Ollama app first.

```powershell
pip install -r requirements.txt
streamlit run app.py
```

![The web page showing a real briefing on Bajaj Finance](results/app.png)

Or from the command line:

```powershell
python war_room.py --offline                                   # fictional company, no internet
python war_room.py --ticker RELIANCE.NS --query "Reliance Industries"
python war_room.py --ticker TCS.NS --query "TCS Tata Consultancy" --rounds 2
python war_room.py --ticker INFY.NS --days 14 --model qwen2.5:7b
```

Output goes to `briefings/<TICKER>_<time>.md` (readable briefing) plus `.json` (everything, for analysis).

## Results so far

Real runs on 28 Dec 2026: `qwen2.5:14b` in Ollama on a Windows PC with an RX 9070 XT (16 GB), live Google News
headlines and Yahoo prices for 16 NSE stocks. The headlines and prices were saved first, so the original code and
the improved code saw exactly the same inputs, once per stock. The improvements were developed on the first 8
stocks; the other 8 were only used for the comparison. Both versions are scored by the same final audit.

| 16 stocks, 64 speaker turns per version | Original | Improved |
|---|---|---|
| False statements left in the briefing | 2 | 0 |
| Numbers quoted without citing their source | 3 | 1 |
| Numbers the audit checked | 120 | 169 |
| Items the sentiment agent rated | 640 headlines | 451 stories |
| Analyst changed stance after the critic | 4 of 16 | 7 of 16 |
| Judge's verdict: neutral / bullish / bearish | 11 / 4 / 1 | 13 / 1 / 2 |
| Average time per stock | 80 s | 58 s |

Two against zero is too few to prove the improved version is more accurate. What it does show is that the model
quotes numbers correctly most of the time, and that the exceptions are easy to miss without a check.

![News sentiment for 16 stocks before and after repeated stories are merged](results/sentiment.png)

Tests: 18 pass. They use a scripted fake model, so they check the plumbing, the web page and the audit rules, not
the model. The web page was also tried by hand with the real `qwen2.5:14b` on Reliance and Bajaj Finance.

### What broke and how I fixed it

- **0.13% became 13%, and the audit passed it.** In the first live run (Reliance, before the comparison above) the
  analyst wrote "a 1-day return of 13%", and the critic and the rebuttal repeated it. The citation `Q:return_1d_pct`
  was real, and the old audit only checked that the ID existed. Facts now carry their % sign, and the audit compares
  the numbers.
- **A true citation with a false claim.** HDFC Bank was said to be "trading below its 200-day moving average" while it
  was above it. There is no number in that sentence, so the audit now checks moving-average claims too.
- **One story, 24 headlines.** 24 of the 40 TCS headlines were about the same H-1B visa report, which pushed the
  sentiment to -0.15. Merged into one story it is +0.30. A story that many outlets ran still counts for more, but 8
  reports count as 4, not 8.
- **Not everything in Google News is news.** 19 of the 40 Maruti results were used-car adverts, photo galleries and
  car comparison pages. They are dropped before rating.
- **The checker needed checking.** Early versions of the audit raised false alarms: it read "Decline 1.42%" as the
  date "Dec 1", and treated "between 50 and 70" in a sentence about RSI as made-up data. Each one is now a test.

### What it still gets wrong

Reading the improved briefings by hand shows mistakes in reasoning that the audit cannot see, because the numbers are right:

- L&T: the critic said a P/E of 30.38 is "higher than the industry average of 38.92".
- Titan: a 7.3% fall from the 1-year high was taken as a sign the stock "may be overbought", and the judge repeated it.
- The analyst called an RSI of 36 to 42 "oversold" for three stocks; the usual limit is 30. The critic caught it once.
- The judge's confidence is 0.7 in 13 of 16 runs, so that number carries little information.
- The hint for off-topic citations only looks for shared words. It raises many false alarms, so treat it as a list to skim.
- Sentiment for near-identical headlines ranged from -0.2 to -0.9 within one run, so small differences mean little.

### Repeat the comparison

```powershell
python benchmark.py snapshot                     # saves today's headlines and prices in runs/inputs
python benchmark.py run --out runs/after         # about 15 minutes for 16 stocks
git worktree add ../../war_room_old 06cbf2f      # the original code
python benchmark.py run --code ../../war_room_old/02_news_war_room --out runs/before
python benchmark.py score runs/before runs/after
python benchmark.py chart results/sentiment.png --before runs/before --after runs/after
```

The saved headlines stay on your PC and are not in this repo, so a new snapshot will give different numbers.

## More experiments to try

- **Sentiment vs next-week return:** save the weighted sentiment daily for a month, then correlate
  it with the following 5-day return. (Expect a weak signal. Reporting that honestly is a strong portfolio move.)
- **7B vs 14B:** run the benchmark with `--model qwen2.5:7b` and compare false statements and time.
- **Debate rounds:** does `--rounds 2` change the verdict versus `--rounds 1`?

## Notes

- NSE tickers end in `.NS` (BSE: `.BO`). Yahoo data can lag or have gaps.
- Google News RSS needs no key, but it's unofficial and can change format; `data_sources.py` is the one place to fix.
