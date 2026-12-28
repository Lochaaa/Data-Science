# Multi-Agent News War Room

Six agents analyse a stock together, and argue:

| Agent | Type | Job |
|---|---|---|
| Scout | code | Pulls recent headlines from Google News RSS, drops price-quote and used-car pages, merges repeated stories |
| Quant | code | Returns, volatility, RSI, moving averages, drawdown, volume spikes (Yahoo Finance). For NSE stocks also market facts from [NSE's MCP server](nse_mcp.py) |
| Sentiment | LLM | Scores every headline −1…+1 with relevance; relevance-weighted aggregate |
| Analyst | LLM | Writes a thesis; every point must cite evidence IDs (`N3`, `Q:rsi_14`) |
| Critic | LLM | Attacks the thesis: cherry-picking, ignored evidence, invented facts |
| Judge | LLM | Weighs both sides; may say "insufficient" |

An **evidence audit** ([audit.py](audit.py), plain code, no LLM) checks what each speaker says:

- Does every cited ID exist?
- Does every number match the evidence cited for it, at the precision it was written with?
- Is the price really above or below the moving average the speaker names? Is there really a golden cross?
- Did the stock really beat, or trail, the Nifty 50 over the period the speaker names?
- Is a stock called "oversold" or "overbought" really below an RSI of 30, or above 70?

A speaker whose turn fails is shown its errors and gets one chance to correct them. Whatever is still wrong is
listed in the briefing.

> **Analysis and learning only. Not investment advice. It places no trades.**

## Run

In the browser: type a company name in the search box at the top (about 3,600 NSE stocks, or enter another Yahoo ticker)
and press **Check this stock**. Watch the agents argue live, then read the verdict, the headlines, the price chart and
the fact check. Earlier briefings can be reopened from the tiles under the search box. Start the Ollama app first.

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

## NSE's own data, over MCP

The National Stock Exchange runs a free [MCP server](https://www.nseindia.com/nse-mcp): no account, no key.
[nse_mcp.py](nse_mcp.py) calls it with plain `requests`. The code chooses the tools, not the model, so every run gets
the same facts and the audit can check them:

| Fact | Why it helps |
|---|---|
| Return against the Nifty 50 over 1 and 6 months, and beta | Separates "the stock fell" from "everything fell" |
| Nifty 50 day change, share of stocks that rose, India VIX | The market's mood that day |
| Dividends, splits and bonuses in the last year | Explains price jumps that are not news |
| One year of prices for small (SME) stocks | Yahoo only keeps their last day |

Other prices still come from Yahoo, because NSE's history is not adjusted for splits. For the SME stocks
`nse_mcp.py` does that adjustment itself; on two large stocks the result was within 0.5% of Yahoo's on every day of
the year. If NSE can't be reached, the debate runs without these facts. `--no-nse` turns them off.

NSE offers this for information, not for commercial use or redistribution, so its numbers are not in this repo and
briefings stay on your PC. The list of stocks and their names comes from Yahoo.

## Results so far

Real runs on 28 Dec 2026: `qwen2.5:14b` in Ollama on a Windows PC with an RX 9070 XT (16 GB), live Google News
headlines and Yahoo prices for 16 NSE stocks. The headlines and prices were saved first, so the original code and
the improved code saw exactly the same inputs, once per stock. The improvements were developed on the first 8
stocks; the other 8 were only used for the comparison. Both versions are scored by the same final audit.

| 16 stocks, 64 speaker turns per version | Original | Improved |
|---|---|---|
| Turns with a false statement | 5 | 11 |
| Numbers quoted without citing their source | 3 | 1 |
| Numbers the audit checked | 120 | 169 |
| Items the sentiment agent rated | 640 headlines | 451 stories |
| Analyst changed stance after the critic | 4 of 16 | 7 of 16 |
| Judge's verdict: neutral / bullish / bearish | 11 / 4 / 1 | 13 / 1 / 2 |
| Average time per stock | 80 s | 58 s |

**The first count was too kind.** I first reported 2 false statements against 0. The audit had no rule for "oversold"
and "overbought", and the model often uses those words for an RSI in the normal range. With that rule added, the same
saved runs score 5 against 11, and all 11 are RSI claims. So these runs do not show that the improved version is more
truthful. What did improve is repeated news, which is merged, and the time per stock.

Since then the model is told what the RSI figure means ("41.8, normal, between 30 and 70") and a wrong claim is sent back.
I have not repeated all 16 stocks. One live debate on Asian Paints, where the analyst had called 41.8 oversold a few hours
earlier, no longer made the claim.

![News sentiment for 16 stocks before and after repeated stories are merged](results/sentiment.png)

Tests: 31 pass. They use a scripted fake model, so they check the plumbing, the web page and the audit rules, not
the model. The web page was also tried by hand with the real `qwen2.5:14b` on Reliance, Bajaj Finance and a small SME stock.

### Did the NSE facts help?

Same 16 stocks, same saved headlines and prices, same day, `qwen2.5:14b`:

| | Without NSE facts | With NSE facts |
|---|---|---|
| Judge's verdict: neutral / bullish / bearish | 13 / 1 / 2 | 6 / 5 / 5 |
| Analyst changed stance after the critic | 7 of 16 | 2 of 16 |
| Turns with a false statement, not counting RSI claims | 0 of 64 | 5 of 64 |
| Turns with a false statement, with RSI claims | 11 of 64 | 13 of 64 |

They made the verdicts more decisive, but **not shown to be better**: that needs weeks of later prices. They also gave
the model something new to get wrong:

1. **First version:** the index's return was a fact of its own, and in several debates the model quoted it as the
   *stock's* return. Putting both returns and the gap in one sentence stopped that in the next 16 debates.
2. **Second version** (the table above): in 3 of the 16 debates a speaker had the direction backwards, such as
   "underperformed" for a stock that was ahead. All the numbers were right, so the audit passed them. I found these by
   reading the debates, then added the direction check that now counts them.
3. **With the check:** I re-ran only those 3 stocks. The mistake came up once, was caught, and the analyst corrected
   it. No false statements were left in those three.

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
- **Price pages counted as news.** For a small company, Aatmaj Healthcare, all 9 "headlines" were price pages and company
  profiles, some of other companies, and they gave a news score of +0.58. Such pages are now dropped, and the web page
  says so when no real news about the company is left.
- **The same amount in two units.** A headline said 47.9 million rupees and the analyst wrote 4.79 crore, which is equal.
  The audit called it an error. It now converts between lakh, crore, million and billion.
- **The checker needed checking.** Early versions of the audit raised false alarms: it read "Decline 1.42%" as the
  date "Dec 1", and treated "between 50 and 70" in a sentence about RSI as made-up data. Each one is now a test.

### What it still gets wrong

Reading the improved briefings by hand shows mistakes in reasoning that the audit cannot see, because the numbers are right:

- L&T: the critic said a P/E of 30.38 is "higher than the industry average of 38.92".
- Titan: a 7.3% fall from the 1-year high was taken as a sign the stock "may be overbought", and the judge repeated it.
- The judge's confidence is 0.7 in 13 of 16 runs, so that number carries little information.
- The hint for off-topic citations only looks for shared words. It raises many false alarms, so treat it as a list to skim.
- Sentiment for near-identical headlines ranged from -0.2 to -0.9 within one run, so small differences mean little.

### Repeat the comparison

```powershell
python benchmark.py snapshot                     # saves today's headlines and prices in runs/inputs
python benchmark.py run --out runs/after         # about 15 minutes for 16 stocks
python benchmark.py run --out runs/nse --nse     # the same with NSE facts; run it on the day of the snapshot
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
- Small companies often have little news. With fewer than 3 headlines the web page looks back 30 days instead, and it
  stops if there are still none.
- Google News RSS needs no key, but it's unofficial and can change format; `data_sources.py` is the one place to fix.
