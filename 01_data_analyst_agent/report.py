"""One-file HTML report of an analysis: data quality, key charts, features and model results.

    html = build_report("customers", df, target="churned", trained=result, explanation=ex)
    Path("report.html").write_text(html, encoding="utf-8")

Charts are interactive Plotly figures. By default the page loads plotly.js from its CDN, which
keeps the file small enough to email; offline=True embeds it instead.
"""
from __future__ import annotations

import html
from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from eda import correlations, overview, quality_issues, target_summary, top_correlated_pairs
from modeling import TASK_LABEL, detect_task

BLUE, GREY = "#257de0", "#9e9e9e"
DIVERGING = [[0, "#c43a3b"], [0.25, "#f09a9a"], [0.5, "#9e9e9e"], [0.75, "#84b9f3"], [1, "#1757ac"]]

CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:#1d1d1f;max-width:1080px;
     margin:40px auto;padding:0 24px;line-height:1.5}
h1{font-size:28px;margin-bottom:4px} h2{font-size:20px;margin-top:40px;border-bottom:1px solid #e5e5e5;
     padding-bottom:6px} .sub{color:#6e6e73;margin-top:0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:20px 0}
.kpi{border:1px solid #e5e5e5;border-radius:10px;padding:12px 14px}
.kpi .l{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:#6e6e73}
.kpi .v{font-size:22px;font-weight:600}
table{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid #eee} th{color:#6e6e73;font-weight:500}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.note{color:#6e6e73;font-size:13px} .sev-high{color:#c43a3b;font-weight:600} .sev-medium{color:#b26b00}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px} @media(max-width:800px){.grid{grid-template-columns:1fr}}
footer{margin-top:48px;color:#6e6e73;font-size:12px}
"""


def _fig(fig, height=340) -> str:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=44, b=10), template="plotly_white",
                      font=dict(size=12), title=dict(font=dict(size=14)), showlegend=False)
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displayModeBar": False})


def _table(df: pd.DataFrame, max_rows: int = 20) -> str:
    rows = []
    for _, r in df.head(max_rows).iterrows():
        cells = []
        for c, v in r.items():
            if isinstance(v, float):
                cells.append(f'<td class="num">{v:,.4g}</td>')
            elif c == "severity":
                cells.append(f'<td class="sev-{html.escape(str(v))}">{html.escape(str(v).title())}</td>')
            else:
                cells.append(f"<td>{html.escape(str(v))}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _kpis(items) -> str:
    return '<div class="kpis">' + "".join(
        f'<div class="kpi"><div class="l">{html.escape(l)}</div><div class="v">{html.escape(str(v))}</div></div>'
        for l, v in items) + "</div>"


def _plotly_script(offline: bool) -> str:
    """Embed plotly.js (about 4.5 MB, works without internet) or load it from the CDN."""
    from plotly.offline import get_plotlyjs, get_plotlyjs_version
    if offline:
        return f"<script>{get_plotlyjs()}</script>"
    return f"<script src='https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js'></script>"


def build_report(name: str, df: pd.DataFrame, target: str | None = None, plan: list[dict] | None = None,
                 benchmark_scores: pd.DataFrame | None = None, trained=None, explanation: dict | None = None,
                 author: str = "", notes: str = "", offline: bool = False) -> str:
    ov = overview(df)
    task = detect_task(df, target)
    parts = [f"<h1>{html.escape(name)}</h1>",
             f'<p class="sub">Exploratory analysis{" and modelling of " + html.escape(target) if target else ""}'
             f' · {date.today():%d %B %Y}{" · " + html.escape(author) if author else ""}</p>']
    if notes.strip():
        parts.append(f"<p>{html.escape(notes)}</p>")
    parts.append(_kpis([("Rows", f"{ov['rows']:,}"), ("Columns", ov["columns"]),
                        ("Missing cells", f"{ov['missing_cells_pct']}%"), ("Duplicate rows", f"{ov['duplicate_rows']:,}"),
                        ("Task", TASK_LABEL[task].split(" (")[0])]))

    # data quality
    issues = quality_issues(df, target)
    parts.append("<h2>Data quality</h2>")
    if issues:
        parts.append(_table(pd.DataFrame(issues)))
    else:
        parts.append("<p>No issues found.</p>")

    # relationships
    corr = correlations(df)
    charts = []
    if not corr.empty:
        fig = go.Figure(go.Heatmap(z=corr.values, x=list(corr.columns), y=list(corr.index), zmin=-1, zmax=1,
                                   colorscale=DIVERGING, xgap=2, ygap=2,
                                   hovertemplate="%{y} · %{x}<br>r = %{z:.3f}<extra></extra>"))
        fig.update_layout(title="Rank correlation between numeric columns", yaxis_autorange="reversed")
        charts.append(_fig(fig, max(340, 28 * len(corr) + 120)))
    if target:
        ts = target_summary(df, target).head(12).iloc[::-1]
        fig = px.bar(ts, x="mutual_info", y="feature", orientation="h", color_discrete_sequence=[BLUE],
                     labels={"mutual_info": "mutual information", "feature": ""},
                     title=f"What tells you most about {target}")
        charts.append(_fig(fig, 28 * len(ts) + 120))
    if charts:
        parts.append("<h2>Relationships</h2><div class='grid'>" + "".join(f"<div>{c}</div>" for c in charts) + "</div>")
        pairs = top_correlated_pairs(corr, 6) if not corr.empty else pd.DataFrame()
        if len(pairs):
            parts.append('<p class="note">Strongest pairs: ' + "; ".join(
                f"{html.escape(a)} / {html.escape(b)} ({r:+.2f})" for a, b, r in pairs.itertuples(index=False)) + "</p>")

    # target distribution
    if target:
        if task == "regression":
            fig = px.histogram(df, x=target, nbins=50, color_discrete_sequence=[BLUE], title=f"Distribution of {target}")
        else:
            vc = df[target].astype(str).value_counts().head(15).reset_index()
            vc.columns = [target, "rows"]
            fig = px.bar(vc, x=target, y="rows", color_discrete_sequence=[BLUE], title="Class balance")
        parts.append(_fig(fig, 300))

    # features
    if plan:
        on = [s for s in plan if s.get("enabled", True)]
        parts.append("<h2>Feature engineering</h2>")
        parts.append(_table(pd.DataFrame([{"step": s["op"].replace("_", " "),
                                           "columns": ", ".join(s["columns"]) or "(rows)", "why": s["reason"]}
                                          for s in on]), 30))

    # models
    if benchmark_scores is not None or trained is not None:
        parts.append("<h2>Models</h2>")
    if benchmark_scores is not None:
        parts.append("<p>Quick cross-validated baseline (default settings):</p>")
        parts.append(_table(benchmark_scores.drop(columns=[c for c in benchmark_scores if c.endswith("±")])))
    if trained is not None:
        r = trained
        parts.append(f"<p>Tuned on {r.info['train_rows']:,} rows ({r.split}); the best family was "
                     f"<b>{html.escape(r.model_name)}</b>. Scores on the {r.info['test_rows']:,} held-out rows:</p>")
        parts.append(_kpis([(k, f"{v:.3f}") for k, v in r.test_metrics.items()]))
        lb = r.leaderboard.drop(columns=["best settings"])
        parts.append(_table(lb))
        if explanation is not None:
            from trainer import shap_importance
            imp = shap_importance(explanation).head(12).iloc[::-1]
            label = "mean |SHAP value|" if explanation["method"] == "SHAP" else "permutation importance"
            fig = px.bar(x=imp.values, y=imp.index, orientation="h", color_discrete_sequence=[BLUE],
                         labels={"x": label, "y": ""}, title="Features the model relies on most")
            parts.append(_fig(fig, 28 * len(imp) + 120))
        if max(r.test_metrics.values()) > 0.99:
            parts.append('<p class="note">Near-perfect scores usually mean a feature is only known after the '
                         'outcome or is computed from it. Worth checking before trusting the model.</p>')

    parts.append(f"<footer>Built with the Data Analyst Workbench (pandas, scikit-learn, SHAP, Plotly).</footer>")
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>{html.escape(name)}</title>"
            + _plotly_script(offline) +
            f"<style>{CSS}</style></head><body>{''.join(parts)}</body></html>")
