# Autonomous Data Analyst Agent

Hand it a CSV. It profiles the data, plans an analysis, writes and runs pandas code cell by cell
(fixing its own errors), hunts for anomalies, writes a report, then **fact-checks its own report**
by turning every numeric claim into a Python expression and running it on the data.

```
CSV ──► profile (code) ──► plan questions (LLM) ──► for each question:
                                                      write code (LLM) ─► run in kernel ─► error? fix & retry
                                                      summarise output (LLM, numbers from output only)
        ──► write report (LLM) ──► extract claims + check code (LLM) ──► run checks ──► hallucination rate
```

## Run

```powershell
python sample_data/make_sample.py               # makes sales.csv with 4 planted anomalies
python agent.py sample_data/sales.csv
python score_run.py                              # did it find the planted anomalies?

python agent.py your_data.csv --goal "Why did churn rise in Q3?" --questions 6 --model qwen2.5-coder:14b
```

Each run writes `runs/<timestamp>/` with:
- `report.md`: the report, a self-verification table (✅ verified / ❌ refuted / ⚠️ uncheckable), and the code behind every finding
- `charts/`: any plots the agent made
- `trace.jsonl`: every LLM step, code cell, output and error (for auditing)
- `stats.json`: cells run, errors, self-fixes, claims verified/refuted, hallucination rate

## What makes it interesting

- **Persistent sandboxed kernel** (`kernel.py`): code runs in a child process with state kept between cells,
  a per-cell timeout, and auto-restart on hangs. One bad cell never kills the agent.
- **Self-repair loop**: failed cells go back to the model with the traceback (up to 3 attempts).
- **Grounded summaries**: findings may only use numbers that appear in the executed output.
- **Self-verification**: the report is audited against the raw data, so you get a measured
  hallucination rate per run instead of "trust me".
- **Planted-anomaly benchmark**: `make_sample.py` hides a Pune App outage, a x100 pricing bug in Jaipur,
  a discount → rating effect in Fashion, and missing ratings on the Website channel. `score_run.py` checks which were found.

## Experiments to put in your README

| Experiment | How |
|---|---|
| Model size vs quality | Same CSV with `--model qwen2.5:7b` and `qwen2.5:14b`; compare anomalies found + hallucination rate |
| Does fact-checking matter? | Count refuted claims; edit the report prompt and see if the rate drops |
| Self-fix value | `stats.json → self_fixes`: how many answers would have been lost without retries |

## Safety note

The kernel isolates crashes; it is **not** a security sandbox. Generated code runs on your machine
with your permissions (a small guard blocks shell, network and file-deletion calls). Use trusted data and
a virtual environment.
