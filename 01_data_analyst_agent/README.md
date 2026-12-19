# Autonomous Data Analyst Agent

Hand it a CSV. It profiles the data, plans an analysis, writes and runs pandas code cell by cell
(fixing its own errors), hunts for anomalies, writes a report, then **fact-checks its own report**
by turning every numeric claim into a Python expression and running it on the data.

```
CSV ──► profile + anomaly scan (code) ──► plan questions (LLM) ──► for each question:
                                                      write code (LLM) ─► run in kernel ─► error? fix & retry
                                                      summarise output (LLM, numbers from output only)
        ──► write report (LLM) ──► extract specific claims + code for true value (LLM) ──► compare (code) ──► claim error rate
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
- `stats.json`: cells run, errors, self-fixes, claims verified/refuted, claim error rate

## What makes it interesting

- **Persistent sandboxed kernel** (`kernel.py`): code runs in a child process with state kept between cells,
  a per-cell timeout, and auto-restart on hangs. One bad cell never kills the agent.
- **Self-repair loop**: failed cells go back to the model with the traceback (up to 3 attempts).
- **Grounded summaries**: findings may only use numbers that appear in the executed output.
- **Anomaly scan** (`scan.py`): before planning, a fast statistical sweep flags leads: extreme values and
  where they cluster, missing data concentrated in one group, segments whose weekly volume collapses,
  and relationships that exist only inside one group. The agent must verify these with code; the scan never
  writes conclusions.
- **Self-verification**: every specific claim in the report (a number or a name) is recomputed from the raw
  data and compared in Python ("report says X, data says Y"). Vague sentences aren't scored, so the
  claim error rate measures real factual mistakes.
- **Planted-anomaly benchmark**: `make_sample.py` hides a Pune App outage, a x100 pricing bug in Jaipur,
  a discount → rating effect in Fashion, and missing ratings on the Website channel. `score_run.py` checks which were found.

## Experiments to put in your README

| Experiment | How |
|---|---|
| Model size vs quality | Same CSV with `--model qwen2.5:7b` and `qwen2.5:14b`; compare anomalies found + claim error rate |
| Does fact-checking matter? | Count refuted claims; edit the report prompt and see if the rate drops |
| Does the scan matter? | Set `self.signals = []` in `agent.py` and compare anomalies found (first run without it found 0/4) |
| Self-fix value | `stats.json → self_fixes`: how many answers would have been lost without retries |

## Safety note

The kernel isolates crashes; it is **not** a security sandbox. Generated code runs on your machine
with your permissions (a small guard blocks shell, network and file-deletion calls). Use trusted data and
a virtual environment.
