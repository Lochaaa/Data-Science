"""Data Analyst Workbench: a web app for a first pass over any tabular dataset.

    streamlit run app.py

Load one or more files (CSV, Excel, Parquet), and the app gives you:
  Data        every table, how it was read, and suggested joins between tables
  Overview    size, column types, data-quality issues with suggested fixes
  Explore     distributions, relationships, correlations, trends over time
  Target      what relates to the column you want to predict
  Features    an initial feature-engineering plan you can edit, apply and export as code
  Models      suggested model families and a cross-validated baseline benchmark
  AI analyst  the LLM agent (local Ollama) that writes and runs its own analysis code

Everything except the AI analyst and the optional AI summary is plain pandas and
scikit-learn, so those numbers are computed, not generated.
"""
from __future__ import annotations

import json
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui_agent
from eda import (category_target_table, column_kind, correlations, datetime_summary, overview, profile_columns,
                 quality_issues, target_summary, top_correlated_pairs)
from features import apply_plan, plan_features, plan_to_code
from loaders import Table, find_join_keys, merge_tables, read_upload, to_csv_bytes
from modeling import TASK_LABEL, TASK_SHORT, benchmark, cluster_scan, detect_task, suggest_models

st.set_page_config(page_title="Data Analyst Workbench", page_icon=":material/analytics:", layout="wide")

# Validated categorical order (dataviz reference palette); sequential blue; diverging red <-> gray <-> blue.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DIVERGING = [[0, "#c43a3b"], [0.25, "#f09a9a"], [0.5, "#9e9e9e"], [0.75, "#84b9f3"], [1, "#1757ac"]]
SEV_LABEL = {"high": "🔴 High", "medium": "🟠 Medium", "low": "🔵 Low"}

st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1400px;}
h1, h2, h3, h4, h5 {letter-spacing: -0.01em;}
.wb-header h2 {margin:0; padding:0;}
.wb-sub {opacity:.65; font-size:.92rem; margin:.2rem 0 1.2rem 0;}
.kpi {border:1px solid rgba(128,128,128,.25); border-radius:10px; padding:.85rem 1rem; height:100%;}
.kpi .label {font-size:.74rem; text-transform:uppercase; letter-spacing:.05em; opacity:.6;}
.kpi .value {font-size:1.5rem; font-weight:650; margin-top:.15rem; white-space:nowrap; overflow:hidden;
             text-overflow:ellipsis;}
.kpi .note {font-size:.8rem; opacity:.65; min-height:1.1rem;}
.card {border:1px solid rgba(128,128,128,.25); border-radius:10px; padding:1rem 1.1rem; margin-bottom:.75rem;}
.card .title {font-weight:650; margin-bottom:.3rem;}
.card .meta {font-size:.83rem; opacity:.72; line-height:1.45;}
.pill {display:inline-block; font-size:.72rem; padding:.08rem .5rem; border-radius:999px; font-weight:500;
       border:1px solid rgba(37,125,224,.45); color:#257de0; margin-right:.3rem;}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# State and cached computations
# --------------------------------------------------------------------------- #
def tables() -> dict[str, Table]:
    return st.session_state.setdefault("tables", {})


def active() -> tuple[str | None, pd.DataFrame | None]:
    name = st.session_state.get("active")
    t = tables().get(name)
    return (name, t.df) if t else (None, None)


def target() -> str | None:
    _, df = active()
    tg = st.session_state.get("target")
    return tg if df is not None and tg in df.columns else None


def reset_results() -> None:
    st.session_state.engineered = None
    st.session_state.bench = None


def add_tables(new: list[Table]) -> None:
    for t in new:
        tables()[t.name] = t
    if new:
        st.session_state.active = new[0].name
        st.session_state.target = None
        reset_results()


@st.cache_data(show_spinner=False)
def c_overview(df):
    return overview(df)


@st.cache_data(show_spinner=False)
def c_profile(df):
    return profile_columns(df)


@st.cache_data(show_spinner=False)
def c_issues(df, tg):
    return quality_issues(df, tg)


@st.cache_data(show_spinner=False)
def c_corr(df):
    return correlations(df)


@st.cache_data(show_spinner="Measuring how each column relates to the target…")
def c_target(df, tg):
    return target_summary(df, tg)


@st.cache_data(show_spinner=False)
def c_plan(df, tg):
    return plan_features(df, tg)


def kpi(col, label: str, value, note: str = "") -> None:
    col.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value" title="{value}">{value}</div>'
                 f'<div class="note">{note}</div></div>', unsafe_allow_html=True)


def header(title: str, sub: str) -> None:
    st.markdown(f'<div class="wb-header"><h2>{title}</h2></div><div class="wb-sub">{sub}</div>',
                unsafe_allow_html=True)


def chart(fig, height: int = 360) -> None:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=48, b=10), font=dict(size=12),
                      legend=dict(orientation="h", y=1.1, x=0, title=None), bargap=0.15,
                      title=dict(font=dict(size=14)))
    st.plotly_chart(fig, width="stretch", theme="streamlit")


def need_data() -> bool:
    if active()[1] is None:
        st.info("Load a dataset from the sidebar to begin: upload files or use the sample data.",
                icon=":material/upload_file:")
        return True
    return False


def none_label(c):
    return "None" if c is None else c


# --------------------------------------------------------------------------- #
# Sidebar: data in, dataset and target choice (shared by every page)
# --------------------------------------------------------------------------- #
def sidebar() -> None:
    with st.sidebar:
        st.markdown("### :material/analytics: Data Analyst Workbench")
        st.caption("EDA, feature engineering and model baselines for any tabular data, plus a local AI analyst.")
        files = st.file_uploader("Upload data files", type=["csv", "tsv", "txt", "xlsx", "xls", "xlsm", "parquet"],
                                 accept_multiple_files=True,
                                 help="CSV, Excel (every sheet becomes a table) or Parquet. Several files at once.")
        seen = st.session_state.setdefault("seen_uploads", set())
        for f in files or []:
            key = (f.name, f.size)
            if key in seen:
                continue
            seen.add(key)
            try:
                add_tables(read_upload(f.name, f.getvalue()))
            except Exception as e:  # show the reason, keep the app alive
                st.error(f"{f.name}: {e}")
        if st.button("Load sample sales data", icon=":material/dataset:", width="stretch"):
            ui_agent.ensure_sample()
            t = read_upload("sales.csv", ui_agent.SAMPLE.read_bytes())[0]
            t.name, t.notes = "sample: sales", ["4 planted anomalies"]
            add_tables([t])
        if tables():
            st.divider()
            names = list(tables())
            if st.session_state.get("active") not in names:
                st.session_state.active = names[0]
            st.selectbox("Dataset", names, key="active", on_change=lambda: (
                st.session_state.update(target=None), reset_results()))
            _, df = active()
            if st.session_state.get("target") not in df.columns:
                st.session_state.target = None
            st.selectbox("Target column (what to predict)", [None] + list(df.columns), key="target",
                         format_func=lambda c: "None (explore only)" if c is None else c, on_change=reset_results)
            st.caption(f"{len(df):,} rows × {df.shape[1]} columns")


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_data() -> None:
    header("Data", "Every table you loaded, how it was read, and how the tables connect.")
    if not tables():
        st.info("Upload one or more files in the sidebar (CSV, Excel or Parquet), or load the sample data.",
                icon=":material/upload_file:")
        st.markdown("##### What you get")
        c = st.columns(3)
        for col, (t, d) in zip(c * 2, [
                ("Overview", "Size, column types and every data-quality issue with a suggested fix."),
                ("Explore", "Distributions, relationships, correlations and trends, all interactive."),
                ("Target", "Which columns relate to what you want to predict, and how."),
                ("Features", "An editable feature-engineering plan, applied and exported as Python code."),
                ("Models", "Suggested model families and a cross-validated baseline benchmark."),
                ("AI analyst", "A local LLM agent that writes, runs and fact-checks its own analysis.")]):
            col.markdown(f'<div class="card"><div class="title">{t}</div><div class="meta">{d}</div></div>',
                         unsafe_allow_html=True)
        return

    cols = st.columns(3)
    for i, (name, t) in enumerate(tables().items()):
        notes = "".join(f'<span class="pill">{n}</span>' for n in t.notes)
        cols[i % 3].markdown(
            f'<div class="card"><div class="title">{name}</div>'
            f'<div class="meta">{len(t.df):,} rows × {t.df.shape[1]} columns · from {t.source}</div>'
            f'<div style="margin-top:.45rem">{notes}</div></div>', unsafe_allow_html=True)

    if len(tables()) > 1:
        st.markdown("##### Suggested joins")
        keys = find_join_keys(list(tables().values()))
        if not keys:
            st.caption("No shared columns with overlapping values were found between these tables.")
        else:
            kdf = pd.DataFrame(keys)
            kdf["overlap"] = (kdf["overlap"] * 100).round(1).astype(str) + "%"
            st.dataframe(kdf.drop(columns="score"), hide_index=True, width="stretch")
            names = list(tables())
            best = keys[0]
            c1, c2, c3, c4, c5 = st.columns([1.2, 1.2, 1, .8, .8], vertical_alignment="bottom")
            left = c1.selectbox("Left table", names, index=names.index(best["left"]))
            right = c2.selectbox("Right table", names, index=names.index(best["right"]))
            common = sorted(set(tables()[left].df.columns) & set(tables()[right].df.columns))
            on = c3.selectbox("Join column", common or ["(none)"],
                              index=common.index(best["column"]) if best["column"] in common else 0)
            how = c4.selectbox("Join type", ["left", "inner", "outer"])
            if c5.button("Merge", icon=":material/merge:", width="stretch"):
                if left == right or on not in common:
                    st.error("Pick two different tables that share the join column.")
                else:
                    m = merge_tables(tables()[left].df, tables()[right].df, on, how)
                    add_tables([Table(f"{left} + {right}", m, "merge", [f"{how} join on {on}"])])
                    st.rerun()

    name, df = active()
    st.markdown(f"##### Preview · {name}")
    st.dataframe(df.head(200), width="stretch", height=320)


def page_overview() -> None:
    header("Overview", "Size, structure and data quality of the selected dataset.")
    if need_data():
        return
    name, df = active()
    ov = c_overview(df)
    k = st.columns(5)
    kpi(k[0], "Rows", f"{ov['rows']:,}")
    kpi(k[1], "Columns", ov["columns"], " · ".join(f"{v} {t}" for t, v in ov["kinds"].items()))
    kpi(k[2], "Missing cells", f"{ov['missing_cells_pct']}%")
    kpi(k[3], "Duplicate rows", f"{ov['duplicate_rows']:,}")
    kpi(k[4], "Memory", f"{ov['memory_mb']} MB")
    st.write("")

    issues = c_issues(df, target())
    left, right = st.columns([1.6, 1], gap="large")
    with left:
        st.markdown(f"##### Data-quality issues · {len(issues)}")
        if issues:
            idf = pd.DataFrame(issues)
            idf["severity"] = idf["severity"].map(SEV_LABEL)
            st.dataframe(idf, hide_index=True, width="stretch", height=min(420, 38 + 35 * len(idf)),
                         column_config={"issue": st.column_config.TextColumn(width="medium"),
                                        "suggested fix": st.column_config.TextColumn(width="large")})
        else:
            st.success("No issues found.")
    with right:
        miss = df.isna().mean().mul(100).round(2)
        miss = miss[miss > 0].sort_values().tail(20)
        if len(miss):
            fig = px.bar(x=miss.values, y=miss.index, orientation="h", color_discrete_sequence=[SERIES[0]],
                         labels={"x": "% missing", "y": ""}, title="Missing values by column")
            fig.update_traces(hovertemplate="%{y}: %{x:.2f}% missing<extra></extra>")
            chart(fig, 30 * len(miss) + 130)
        else:
            st.markdown("##### Missing values")
            st.caption("No missing values in any column.")

    st.markdown("##### Column profile")
    prof = c_profile(df)
    num = {c: st.column_config.NumberColumn(c, format="compact") for c in
           ("mean", "std", "min", "median", "max") if c in prof}
    st.dataframe(prof, hide_index=True, width="stretch",
                 column_config={"missing_pct": st.column_config.ProgressColumn(
                     "missing %", min_value=0, max_value=100, format="%.1f%%"),
                     "top": st.column_config.TextColumn("top value / date range"), **num})
    dts = datetime_summary(df)
    if dts:
        st.markdown("##### Date columns")
        st.dataframe(pd.DataFrame(dts), hide_index=True, width="stretch")
    ai_summary(df, name, ov, issues)


def ai_summary(df, name, ov, issues) -> None:
    st.markdown("##### AI summary")
    st.caption("Optional. The local model reads the computed results on this page (not the raw rows) and writes a "
               "short brief. Check it against the tables: it can be wrong.")
    if st.button("Write an AI summary", icon=":material/auto_awesome:"):
        from llm import LLM
        tg = target()
        bench = st.session_state.get("bench") or {}
        facts = {"dataset": name, "overview": ov, "issues": issues[:15],
                 "columns": c_profile(df)[["column", "kind", "missing_pct", "unique"]].to_dict("records")[:40],
                 "target": tg, "task": TASK_LABEL[detect_task(df, tg)],
                 "top_target_relations": c_target(df, tg).head(8).to_dict("records") if tg else None,
                 "benchmark": bench["scores"].to_dict("records") if "scores" in bench else None}
        prompt = ("You are a senior data scientist. From these computed facts about a dataset, write a markdown "
                  "brief with: '### What this data is', '### Data quality: fix first' (3-5 bullets), "
                  "'### Promising signals', '### Suggested next steps' (3-5 concrete bullets). Use only numbers "
                  "that appear in the facts.\n\nFacts:\n" + json.dumps(facts, default=str)[:12000] +
                  '\n\nReply as JSON: {"markdown": "..."}')
        try:
            with st.spinner("The local model is writing…"):
                st.session_state[f"ai_{name}"] = LLM().json(prompt).get("markdown", "")
        except Exception as e:
            st.error(f"Couldn't get a summary from the model: {e}")
    if st.session_state.get(f"ai_{name}"):
        with st.container(border=True):
            st.markdown(st.session_state[f"ai_{name}"])


def page_explore() -> None:
    header("Explore", "Distributions, relationships and trends. Hover any chart for exact values.")
    if need_data():
        return
    _, df = active()
    kinds = {c: column_kind(df[c]) for c in df.columns}
    usable = [c for c in df.columns if kinds[c] not in ("empty", "constant", "id", "text")]
    numeric = [c for c in usable if kinds[c] in ("numeric", "boolean")]
    cats = [c for c in usable if kinds[c] == "categorical"]
    dates = [c for c in usable if kinds[c] == "datetime"]
    if not usable:
        st.caption("No columns to explore.")
        return
    t1, t2, t3, t4 = st.tabs(["Distributions", "Relationships", "Correlations", "Over time"])

    with t1:
        c1, c2 = st.columns([1, 3], gap="large")
        col = c1.selectbox("Column", usable, key="dist_col")
        split = c1.selectbox("Split by", [None] + [c for c in cats if df[c].nunique() <= 4 and c != col],
                             format_func=none_label, key="dist_split", help="Groups with up to 4 levels.")
        s = df[col]
        if kinds[col] in ("numeric", "boolean"):
            log = c1.toggle("Log scale (counts)", key="dist_log")
            x = s.dropna()
            c1.markdown(f"**Mean** {x.mean():,.4g}  \n**Median** {x.median():,.4g}  \n**Std** {x.std():,.4g}  \n"
                        f"**Min / max** {x.min():,.4g} / {x.max():,.4g}  \n**Skew** {x.skew():.2f}  \n"
                        f"**Missing** {s.isna().mean():.1%}")
            fig = px.histogram(df, x=col, color=split, nbins=50, marginal="box", log_y=log, barmode="overlay",
                               opacity=0.75 if split else 1, color_discrete_sequence=SERIES,
                               title=f"Distribution of {col}")
        elif kinds[col] == "datetime":
            fig = px.histogram(df, x=col, color=split, color_discrete_sequence=SERIES, title=f"Rows over {col}")
        else:
            top = s.astype(str).value_counts().head(25)
            c1.markdown(f"**Levels** {s.nunique():,}  \n**Most common** {top.index[0]} ({top.iloc[0]:,})  \n"
                        f"**Missing** {s.isna().mean():.1%}")
            d = df[df[col].astype(str).isin(top.index)]
            fig = px.histogram(d, y=col, color=split, color_discrete_sequence=SERIES,
                               category_orders={col: list(top.index)}, title=f"Most common values of {col}")
        with c2:
            chart(fig, 460)

    with t2:
        if not numeric:
            st.caption("No numeric columns.")
        else:
            c1, c2 = st.columns([1, 3], gap="large")
            x = c1.selectbox("X", usable, key="rel_x")
            y = c1.selectbox("Y", numeric, index=min(1, len(numeric) - 1), key="rel_y")
            color = c1.selectbox("Colour by", [None] + [c for c in cats if df[c].nunique() <= 3],
                                 format_func=none_label, key="rel_c",
                                 help="Groups with up to 3 levels, so the colours stay easy to tell apart.")
            d = df.sample(min(len(df), 5000), random_state=0)
            if kinds[x] == "categorical":
                top = d[x].astype(str).value_counts().head(15).index
                d = d[d[x].astype(str).isin(top)]
                fig = px.box(d, x=x, y=y, color=color, color_discrete_sequence=SERIES, title=f"{y} by {x}")
            else:
                fig = px.scatter(d, x=x, y=y, color=color, opacity=0.6, color_discrete_sequence=SERIES,
                                 title=f"{y} vs {x}" + (" (5,000-row sample)" if len(df) > 5000 else ""))
                fig.update_traces(marker=dict(size=8, line=dict(width=1, color="rgba(255,255,255,.6)")))
            with c2:
                chart(fig, 480)

    with t3:
        corr = c_corr(df)
        if corr.empty:
            st.caption("Needs at least two numeric columns.")
        else:
            c1, c2 = st.columns([2.2, 1], gap="large")
            fig = go.Figure(go.Heatmap(z=corr.values, x=list(corr.columns), y=list(corr.index), zmin=-1, zmax=1,
                                       colorscale=DIVERGING, xgap=2, ygap=2,
                                       hovertemplate="%{y} · %{x}<br>r = %{z:.3f}<extra></extra>"))
            if len(corr) <= 12:
                fig.update_traces(text=corr.round(2).values, texttemplate="%{text}")
            fig.update_layout(title="Rank (Spearman) correlation", yaxis_autorange="reversed")
            with c1:
                chart(fig, max(380, 34 * len(corr) + 130))
            with c2:
                st.markdown("##### Strongest pairs")
                st.dataframe(top_correlated_pairs(corr, 12).round(3), hide_index=True, width="stretch")
                st.caption("Rank correlation catches any steady up-or-down relationship, not only straight lines. "
                           "Blue is positive, red negative.")

    with t4:
        if not dates:
            st.caption("No date columns were detected.")
        else:
            c1, c2 = st.columns([1, 3], gap="large")
            dcol = c1.selectbox("Date column", dates, key="ts_d")
            metric = c1.selectbox("Measure", ["Row count"] + numeric, key="ts_m")
            agg = c1.selectbox("Aggregate", ["sum", "mean", "median"], key="ts_a", disabled=metric == "Row count")
            freq = c1.selectbox("Period", ["D", "W", "MS", "QS"], index=1, key="ts_f",
                                format_func={"D": "Day", "W": "Week", "MS": "Month", "QS": "Quarter"}.get)
            by = c1.selectbox("Split by", [None] + [c for c in cats if df[c].nunique() <= 4],
                              format_func=none_label, key="ts_b")
            g = df.dropna(subset=[dcol]).set_index(dcol)
            keys = [pd.Grouper(freq=freq)] + ([by] if by else [])
            series = g.groupby(keys).size() if metric == "Row count" else g.groupby(keys)[metric].agg(agg)
            ts = series.rename("value").reset_index()
            fig = px.line(ts, x=dcol, y="value", color=by, color_discrete_sequence=SERIES,
                          title="Rows per period" if metric == "Row count" else f"{agg} of {metric} per period")
            fig.update_traces(line=dict(width=2))
            fig.update_layout(hovermode="x unified", yaxis_title=None)
            with c2:
                chart(fig, 460)


def page_target() -> None:
    header("Target", "What relates to the column you want to predict.")
    if need_data():
        return
    _, df = active()
    tg = target()
    if not tg:
        st.info("Choose a target column in the sidebar: the thing you want to predict.", icon=":material/target:")
        return
    task = detect_task(df, tg)
    k = st.columns(4)
    kpi(k[0], "Task", TASK_SHORT[task], TASK_LABEL[task].split(" (")[-1].rstrip(")") if "(" in TASK_LABEL[task] else "")
    kpi(k[1], "Target", tg)
    kpi(k[2], "Missing in target", f"{df[tg].isna().mean():.1%}")
    if task == "regression":
        sk = df[tg].skew()
        kpi(k[3], "Skew", f"{sk:.2f}", "consider predicting log(target)" if abs(sk) > 1 else "")
    else:
        share = df[tg].value_counts(normalize=True)
        kpi(k[3], "Largest class", f"{share.iloc[0]:.0%}", f"'{share.index[0]}'")
    st.write("")

    ts = c_target(df, tg)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        if task == "regression":
            fig = px.histogram(df, x=tg, nbins=60, marginal="box", color_discrete_sequence=[SERIES[0]],
                               title=f"Distribution of {tg}")
        else:
            vc = df[tg].astype(str).value_counts().head(20).reset_index()
            vc.columns = [tg, "rows"]
            fig = px.bar(vc, x=tg, y="rows", color_discrete_sequence=[SERIES[0]], title="Class balance")
        chart(fig, 400)
    with c2:
        top = ts.head(15).iloc[::-1]
        fig = px.bar(top, x="mutual_info", y="feature", orientation="h", color_discrete_sequence=[SERIES[0]],
                     labels={"mutual_info": "mutual information", "feature": ""},
                     title="How much each column tells you about the target")
        fig.update_traces(hovertemplate="%{y}: %{x:.4f}<extra></extra>")
        chart(fig, 400)
    st.caption("Mutual information measures any kind of dependence, not only straight lines. 'direction' is the rank "
               "correlation for numeric columns: positive means higher values go with a higher target.")
    st.dataframe(ts, hide_index=True, width="stretch")

    if len(ts):
        st.markdown("##### Drill into one column")
        c1, c2 = st.columns([1, 3], gap="large")
        f = c1.selectbox("Column", list(ts["feature"]), key="tg_f")
        with c2:
            if column_kind(df[f]) == "categorical":
                st.dataframe(category_target_table(df, f, tg), hide_index=True, width="stretch")
            else:
                d = df[[f, tg]].dropna()
                d = d.sample(min(len(d), 5000), random_state=0)
                if task == "regression":
                    fig = px.scatter(d, x=f, y=tg, opacity=0.5, color_discrete_sequence=[SERIES[0]],
                                     title=f"{tg} vs {f}")
                else:
                    d[tg] = d[tg].astype(str)
                    top = d[tg].value_counts().head(8).index
                    fig = px.box(d[d[tg].isin(top)], x=tg, y=f, color_discrete_sequence=[SERIES[0]],
                                 title=f"{f} by {tg}")
                chart(fig, 420)


def page_features() -> None:
    header("Features", "An initial feature-engineering plan built from the data. Switch steps on or off, apply, "
                       "then download the result and the code.")
    if need_data():
        return
    name, df = active()
    tg = target()
    plan = [dict(s) for s in c_plan(df, tg)]
    if not plan:
        st.success("Nothing to change: the data is already numeric, complete and tidy.")
        return
    edit = pd.DataFrame([{"apply": True, "step": s["op"].replace("_", " "),
                          "columns": ", ".join(s["columns"]) or "(rows)", "why": s["reason"]} for s in plan])
    edited = st.data_editor(edit, hide_index=True, width="stretch", disabled=["step", "columns", "why"],
                            column_config={"apply": st.column_config.CheckboxColumn(width="small"),
                                           "columns": st.column_config.TextColumn(width="medium"),
                                           "why": st.column_config.TextColumn(width="large")},
                            key=f"plan_{name}_{tg}")
    for s, on in zip(plan, edited["apply"]):
        s["enabled"] = bool(on)
    if tg:
        st.caption(f"The target **{tg}** is never transformed.")
    if st.button("Apply the plan", type="primary", icon=":material/build:"):
        with st.spinner("Applying…"):
            st.session_state.engineered = {"name": name, "target": tg, "plan": plan, "df": apply_plan(df, plan, tg),
                                           "code": plan_to_code(plan, tg, f"{name}.csv")}
    eng = st.session_state.get("engineered")
    if eng and eng["name"] == name and eng["target"] == tg:
        e = eng["df"]
        k = st.columns(4)
        kpi(k[0], "Rows", f"{len(df):,} → {len(e):,}")
        kpi(k[1], "Columns", f"{df.shape[1]} → {e.shape[1]}")
        kpi(k[2], "Missing cells", f"{int(df.isna().sum().sum()):,} → {int(e.isna().sum().sum()):,}")
        kpi(k[3], "Numeric features", e.drop(columns=[tg] if tg else []).select_dtypes("number").shape[1])
        st.write("")
        st.dataframe(e.head(100), width="stretch", height=300)
        c1, c2, _ = st.columns([1, 1, 2])
        safe = re.sub(r"[^\w.-]+", "_", name)
        c1.download_button("Engineered CSV", to_csv_bytes(e), f"{safe}_engineered.csv",
                           icon=":material/download:", width="stretch")
        c2.download_button("Python code", eng["code"], f"{safe}_features.py", icon=":material/code:", width="stretch")
        with st.expander("Show the code"):
            st.code(eng["code"], language="python")
        st.caption("Medians and frequencies are computed on the whole table here. For a final model, fit them on the "
                   "training data only (an sklearn Pipeline does this) so nothing leaks from the test set.")


def page_models() -> None:
    header("Models", "Model families that suit this data, and a quick cross-validated baseline.")
    if need_data():
        return
    name, df = active()
    tg = target()
    task = detect_task(df, tg)
    st.markdown(f"**Detected task:** {TASK_LABEL[task]}" + (f" · target **{tg}**" if tg else
                " · choose a target in the sidebar for supervised models"))
    ideas = suggest_models(df, tg)
    cols = st.columns(3)
    for i, m in enumerate(ideas):
        badge = '<span class="pill">first choice</span>' if i == 0 else ""
        cols[i % 3].markdown(f'<div class="card"><div class="title">{m["model"]} {badge}</div>'
                             f'<div class="meta">{m["why"]}</div>'
                             f'<div class="meta" style="margin-top:.45rem"><code>{m["library"]}</code></div></div>',
                             unsafe_allow_html=True)

    eng = st.session_state.get("engineered")
    custom = bool(eng and eng["name"] == name and eng["target"] == tg)
    plan = eng["plan"] if custom else c_plan(df, tg)
    used = "your feature plan from the Features page" if custom else \
        "the default feature plan (edit it on the Features page)"
    st.markdown("##### Baseline benchmark")
    if task == "unsupervised":
        st.caption(f"K-Means for k = 2…8 on scaled numeric columns, using {used}. "
                   "Higher silhouette means better-separated clusters.")
        if st.button("Run cluster scan", type="primary", icon=":material/scatter_plot:"):
            with st.spinner("Clustering…"):
                try:
                    st.session_state.bench = {"key": (name, None), "clusters": cluster_scan(apply_plan(df, plan))}
                except ValueError as e:
                    st.error(str(e))
        b = st.session_state.get("bench")
        if b and b.get("key") == (name, None):
            sil, var = b["clusters"]
            c1, c2 = st.columns(2, gap="large")
            with c1:
                fig = px.line(sil, x="k", y="silhouette", markers=True, color_discrete_sequence=[SERIES[0]],
                              title="Silhouette by number of clusters")
                fig.update_traces(line=dict(width=2), marker=dict(size=9))
                chart(fig)
            with c2:
                fig = px.bar(var.head(15), x="component", y="explained", color_discrete_sequence=[SERIES[0]],
                             title="PCA: share of variance per component")
                chart(fig)
            best = sil.loc[sil["silhouette"].idxmax()]
            st.success(f"Best separated at k = {int(best['k'])} (silhouette {best['silhouette']:.3f}). "
                       f"{int((var['cumulative'] < 0.9).sum()) + 1} components keep 90% of the variance.")
        return

    dates = [c for c in df.columns if column_kind(df[c]) == "datetime"]
    c1, c2, c3 = st.columns([.8, 1.2, 2.5], vertical_alignment="bottom")
    folds = c1.selectbox("Folds", [3, 5, 10], index=1)
    time_ordered = c2.toggle("Time-ordered split", value=False, disabled=not dates,
                             help=f"Sort by {dates[0]} and always test on later rows. Use it for forecasting."
                             if dates else "Needs a date column.")
    c3.caption(f"Uses {used}. Up to 20,000 rows are sampled. A model is only useful if it clearly beats the dummy.")
    if st.button("Run benchmark", type="primary", icon=":material/speed:"):
        src = df.sort_values(dates[0]).reset_index(drop=True) if time_ordered else df
        with st.spinner("Cross-validating 4 models… (usually under a minute)"):
            try:
                scores, imp, info = benchmark(apply_plan(src, plan, tg), tg, folds=folds, time_ordered=time_ordered)
                st.session_state.bench = {"key": (name, tg), "scores": scores, "imp": imp, "info": info}
            except ValueError as e:
                st.error(str(e))
    b = st.session_state.get("bench")
    if b and b.get("key") == (name, tg) and "scores" in b:
        scores, imp, info = b["scores"], b["imp"], b["info"]
        metric = info["metric"]
        best = scores.iloc[1:][metric].idxmax()
        k = st.columns(4)
        kpi(k[0], f"Best {metric}", f"{scores.loc[best, metric]:.3f}", scores.loc[best, "model"])
        kpi(k[1], f"Dummy {metric}", f"{scores.iloc[0][metric]:.3f}", "the bar to beat")
        kpi(k[2], "Rows · features", f"{info['rows']:,} · {info['features']}")
        kpi(k[3], "Validation", info["cv"])
        st.write("")
        c1, c2 = st.columns([1.1, 1], gap="large")
        with c1:
            fig = go.Figure(go.Bar(x=scores[metric], y=scores["model"], orientation="h",
                                   error_x=dict(type="data", array=scores[f"{metric} ±"], thickness=1.5),
                                   marker_color=[SERIES[0] if i == best else "#9e9e9e" for i in scores.index],
                                   hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
            fig.update_layout(title=f"{metric} by model (mean ± std over folds)", yaxis_autorange="reversed")
            chart(fig, 330)
        with c2:
            fig = px.bar(imp.head(12).iloc[::-1], x="importance", y="feature", orientation="h",
                         color_discrete_sequence=[SERIES[0]], labels={"feature": ""},
                         title="Top features (random-forest importance)")
            chart(fig, 330)
        st.dataframe(scores, hide_index=True, width="stretch")
        if scores.loc[best, metric] > 0.99:
            st.warning("A near-perfect score usually means target leakage: a feature that is only known after the "
                       "outcome, or one computed from the target. Check the leakage warnings on the Overview page.")


def page_ai() -> None:
    header("AI analyst", "A local LLM agent plans questions, writes and runs pandas code, fixes its own errors, "
                         "writes a report and fact-checks it against the data.")
    name, df = active()
    ui_agent.page(name, df, is_sample_table=bool(name and name.startswith("sample:")))


# --------------------------------------------------------------------------- #
sidebar()
st.navigation([
    st.Page(page_data, title="Data", icon=":material/table_chart:", url_path="data", default=True),
    st.Page(page_overview, title="Overview", icon=":material/dashboard:", url_path="overview"),
    st.Page(page_explore, title="Explore", icon=":material/query_stats:", url_path="explore"),
    st.Page(page_target, title="Target", icon=":material/target:", url_path="target"),
    st.Page(page_features, title="Features", icon=":material/build:", url_path="features"),
    st.Page(page_models, title="Models", icon=":material/model_training:", url_path="models"),
    st.Page(page_ai, title="AI analyst", icon=":material/smart_toy:", url_path="ai"),
], position="top").run()
