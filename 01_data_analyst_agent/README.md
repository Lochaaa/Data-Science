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

### Web app: Data Analyst Workbench

```powershell
cd 01_data_analyst_agent
python -m venv .venv; .\.venv\Scripts\Activate.ps1   # once
pip install -r requirements.txt
ollama pull qwen2.5:14b                                # once; only the AI pages need Ollama
streamlit run app.py                                   # opens http://localhost:8501
```

Upload one or more files (CSV, Excel with every sheet, Parquet) or load the sample data, pick a dataset
and, optionally, a target column. The pages:

| Page | What it does | Uses an LLM? |
|---|---|---|
| Data | Every table and how it was read (note lines at the top, `;` or tab separators, Excel sheets); suggested join keys between tables, and a one-click merge | No |
| Data: enrich | For one-to-many tables (orders per customer), summarises the "many" side per key (count, sum/mean/min/max, days since last, share of each category) and joins it on. An optional cutoff date keeps later rows out of the features. On a synthetic churn set this took ROC AUC from 0.62 to 0.99 |
| Overview | Rows, columns, missing cells, duplicates; every data-quality issue ranked by severity with a suggested fix (missing values, IDs, constant columns, numbers stored as text, skew, outliers, class imbalance, possible target leakage); full column profile | Optional AI summary |
| Explore | Interactive distributions, relationships (scatter / box), a rank-correlation heatmap with the strongest pairs, and trends over time | No |
| Target | Task type, target distribution or class balance, and how much each column tells you about the target (mutual information, with direction) | No |
| Features | An editable feature-engineering plan with the reason for every step (drop IDs, date parts, imputation with missing flags, log transforms, rare-level grouping, one-hot or frequency encoding, near-duplicate columns). Apply it and download the engineered CSV and the equivalent Python script | No |
| Models | Suggested model families for this data, with reasons; a cross-validated benchmark (dummy, linear, random forest, gradient boosting) with feature importance; K-Means silhouette and PCA when there is no target | No |
| Trainer | Holds out a test set, tunes gradient boosting, random forest and logistic/linear models with randomised search and cross-validation, and keeps the best. Shows test scores, a confusion matrix and ROC curve (or predicted vs actual), and SHAP explanations: overall importance, how each feature's value moves predictions, and a waterfall for any single row. Download the model bundle and a model card, or score a new file in the app | No |
| Report | One HTML file with the data-quality table, correlations, target analysis, feature steps, benchmark, tuned-model scores and SHAP importance. Small by default (charts load from the Plotly CDN) or fully offline | No |
| AI analyst | The LLM agent below, live: scan leads, plan, every code cell with retries, report, self-check and the planted-anomaly score | Yes |

Real checks on a Windows PC with an RX 9070 XT, Python 3.14 and `qwen2.5:14b`, on 20 Dec 2026:

| Check | Result |
|---|---|
| Tests | 37 passed. The agent tests use a scripted fake model; the rows below are real runs |
| Agent on `sales.csv`, start of the day | 4/4 planted anomalies found in 162 s; 2 of 9 questions failed (several statements on one line, repeated on retry) |
| Agent on `sales.csv`, after the fixes (v6 below) | 4/4 and 4/4 in 132 s and 128 s; 1 of 9 and 0 of 9 questions failed |
| Agent self-check, start of the day | 0 of 5 claims refuted, but one "verified" claim had the wrong baseline (Pune App share reported as 25% → 0.00013; it is about 4.4% → 0.3%), so the checker was too lenient |
| Agent self-check, after the fixes | 0 of 5 and 1 of 7 claims refuted. The refuted one was a real slip: "dropped 92.86% during June", when that figure is for 9–22 June only |
| Trainer on nycflights13 `weather.csv`, target `temp` | Gradient boosting, test R² 0.9998, MAE 0.16 °F in 28 s. SHAP shows dew point and humidity carry almost all of it: temperature follows from them by formula, and a random split puts neighbouring hours in train and test. Drop those two columns and split by time for an honest forecast |

Score new data with a downloaded model from the command line:

```powershell
python predict.py churn_model.joblib new_customers.csv   # writes new_customers_predictions.csv
```

The bundle carries the feature steps learned on the training rows (medians, kept categories, one-hot columns), so raw rows go in and unseen categories are handled. Load `.joblib` files only from sources you trust.

Everything outside the AI pages is plain pandas and scikit-learn, so those numbers are computed, not
generated. The AI analyst starts `agent.py` as a separate process and follows its `trace.jsonl`, so a run
from the browser is the same as one from the command line and lands in `runs/`. Files sent to the agent
are saved in `uploads/` (not committed). To use another Ollama address, set
`$env:OLLAMA_URL = "http://host:11434"` before `streamlit run app.py`.

Each run writes `runs/<timestamp>/` with:
- `report.md`: the report, a self-verification table (✅ verified / ❌ refuted / ⚠️ uncheckable), and the code behind every finding
- `charts/`: any plots the agent made
- `trace.jsonl`: every LLM step, code cell, output and error (for auditing)
- `stats.json`: cells run, errors, self-fixes, claims verified/refuted, claim error rate

## What makes it interesting

- **Persistent sandboxed kernel** (`kernel.py`): code runs in a child process with state kept between cells,
  a per-cell timeout, and auto-restart on hangs. One bad cell never kills the agent.
- **Self-repair loop**: failed cells go back to the model with the traceback (up to 3 attempts), with an error-specific hint
  (a missing module, an invented import, a NaN result). Three helpers are preloaded (`helpers.py`: `robust_z`,
  `spearman`, `per_day`) because the model kept reaching for scipy and for numpy/pandas functions that don't exist,
  and averaged per day over only the days that had orders. Days with no orders now count as zero.
- **Grounded summaries**: findings may only use numbers that appear in the executed output.
- **Anomaly scan** (`scan.py`): before planning, a fast statistical sweep flags leads: extreme values and
  where they cluster, missing data concentrated in one group, segments whose weekly volume collapses,
  and relationships that exist only inside one group. The agent must verify these with code.
- **Answers checked against the scan**: an answer whose numbers match nothing the scan measured for that lead is
  rejected and retried. If three attempts fail, the scan's own code measures the lead instead, and the report says so.
  That makes the report more reliable, but such a find is the scan's work and not the model's, so `stats.json` and
  `score_run.py` count these cases (`measured_by_scan`).
- **Self-verification**: every specific claim in the report (a number or a name) is recomputed from the raw
  data and compared in Python ("report says X, data says Y"). Vague sentences aren't scored, so the
  claim error rate measures real factual mistakes. A check that returns True or False counts as yes or no, a check that
  filters on the name it is meant to find proves nothing and is marked uncheckable, and a sentence that states a scan
  lead in the wrong direction ("weaker" for "stronger") is refuted.
- **Planted-anomaly benchmark**: `make_sample.py` hides a Pune App outage, a x100 pricing bug in Jaipur,
  a discount → rating effect in Fashion, and missing ratings on the Website channel. `score_run.py` checks which were found:
  an anomaly only counts when one finding (a paragraph or bullet) names the segment, the column and the effect
  in the right direction, and the matching text is printed so you can check it.

## Results so far

Real runs on `sample_data/sales.csv` with `qwen2.5:14b` in Ollama, on a 16 GB AMD GPU (about 2–3 minutes per run).
Each version was changed because of what the previous run got wrong.

| Version | What changed | Anomalies found | Questions failed | Self-fixes |
|---|---|---|---|---|
| v1 | Plan → code → report, no scan | 0/4 | 1 of 5 | 0 |
| v2 | + statistical anomaly scan feeding the plan, dates parsed on load | 2/4 | 2 of 5 | 0 |
| v3 | + one question per scan lead, error-specific retry hints, repeated code refused | **4/4** | 1 of 9 | 3 |
| v3 again | same code, scored with the stricter scorer | 2/4 | 1 of 9 | 4 |
| v4 | + preloaded `robust_z`/`spearman` helpers, scan lead passed to the code step, baselines kept inside the data's dates, report must cover every lead | **4/4 and 4/4** (2 runs) | 0 of 9, 0 of 9 | 2, 2 |
| v5 | + answers checked against the scan, `per_day`, yes/no checks, scorer rejects wrong directions | 4/4 and 4/4, but the scan measured 2 and 3 of the 7 leads itself | 0 of 9, 0 of 9 | 3, 1 |
| v6 | + helpers refuse wrong input, direction of correlations spelled out, circular checks ignored | **4/4 and 4/4**, all measured by the model | 1 of 9, 0 of 9 | 2, 1 |

What went wrong along the way, and what it taught:

- **Without the scan the model never looks at the right slice.** v1 asked generic questions ("how does revenue
  vary by city?") and missed all four anomalies, because each one only shows up in a combination such as
  city + channel + week.
- **The first fact-checker was wrong, not the model.** It reported a 91% "hallucination rate" because it
  scored vague sentences ("revenue varies significantly") as refuted. Now only claims with a specific number or
  name are scored, and the report shows "report says X, data says Y".
- **Retries were wasted until they were told why.** In v2 the model reached for `scipy` (not installed) and
  re-ran identical code three times. Error-specific hints turned those failures into 3 self-fixes in v3.
- **Two reasonable analysts can disagree.** In v3 the report said Pune App orders fell 92.9%; the fact-checker,
  writing its own code, got 84.6%. Both compared June 9–22 with "the previous two weeks" but chose different
  baselines. The drop is real; the exact size depends on a choice the report didn't spell out.
- **Finding facts isn't the same as connecting them.** The v3 report found the x100 Jaipur price bug *and* said
  Jaipur is the top city by revenue, without noticing that the bug causes the second fact. A human reviewer still
  has to read the report.

- **A plausible comparison can point the wrong way.** Asked to compare June with "the same period last
  year", the model compared 2 orders with 0 orders in 2024, a year the data doesn't contain, and reported an
  *increase*. Leads now carry their direction and baselines must come from inside the data.
- **The checker needs checking too.** In v4 the self-check "refuted" 8 claims, but 6 were correct: its check
  code compared raw prices with robust z-scores. Treat the claim error rate as a rough signal and read the table.
- **A perfect score can hide a wrong sentence.** A run before v5 scored 4/4 although its report said the mispriced
  Jaipur orders had a *lower* median price. The stricter scorer gives that run 3/4. A v5 run scored 4/4 and called the
  Fashion discount–rating link "weaker" (it is -0.26 against -0.05 overall, so stronger). v6 refutes that sentence.
- **Silent zeros are worse than errors.** The model wrote `df['revenue'].apply(robust_z)`, which scored each row
  against itself and returned 0 for all of them. The helper now raises an error that says what to write instead.

Caveats: v1–v3 ran once per row and v4–v6 twice each, and LLM runs vary, so treat these as small samples. The first three rows were
scored with an earlier, looser `score_run.py` (keywords anywhere in the report); v3 again and v4
used a stricter one, and v5–v6 the current one, which also rejects wrong directions.

## More experiments to try

| Experiment | How |
|---|---|
| Is 4/4 stable? | Run v6 five times and report the range of anomalies found and claim error rate |
| Model size vs quality | Same CSV with `--model qwen2.5:7b` and `qwen2.5:14b`; compare anomalies found + claim error rate |
| Does fact-checking matter? | Count refuted claims; edit the report prompt and see if the rate drops |
| Does the scan matter? | Set `self.scan = []` and `self.signals = []` in `agent.py` and compare anomalies found (first run without it found 0/4) |
| Self-fix value | `stats.json → self_fixes`: how many answers would have been lost without retries |

## Safety note

The kernel isolates crashes; it is **not** a security sandbox. Generated code runs on your machine
with your permissions (a small guard blocks shell, network and file-deletion calls). Use trusted data and
a virtual environment.
