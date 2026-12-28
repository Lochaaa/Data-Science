"""Run the war room on several stocks with frozen inputs, so two versions of the code
can be compared on exactly the same headlines and prices.

    python benchmark.py snapshot                      # save today's headlines and prices to runs/inputs/
    python benchmark.py run --out runs/after          # run every saved stock through the agents
    python benchmark.py run --code ../old --out runs/before   # same inputs, another copy of the code
    python benchmark.py score runs/before runs/after  # audit both with the current audit.py
    python benchmark.py chart results/sentiment.png --before runs/before --after runs/after

Needs Ollama for `run`. Everything in runs/ stays on your PC (it is in .gitignore).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "runs" / "inputs"
STOCKS = {
    "RELIANCE.NS": "Reliance Industries", "TCS.NS": "TCS Tata Consultancy", "INFY.NS": "Infosys",
    "HDFCBANK.NS": "HDFC Bank", "ITC.NS": "ITC Ltd", "SBIN.NS": "State Bank of India",
    "BHARTIARTL.NS": "Bharti Airtel", "MARUTI.NS": "Maruti Suzuki",
    # Held out: not looked at while the audit and the story merging were being written.
    "WIPRO.NS": "Wipro", "ICICIBANK.NS": "ICICI Bank", "LT.NS": "Larsen & Toubro", "TATASTEEL.NS": "Tata Steel",
    "SUNPHARMA.NS": "Sun Pharma", "AXISBANK.NS": "Axis Bank", "TITAN.NS": "Titan Company",
    "ASIANPAINT.NS": "Asian Paints",
}


def snapshot():
    from data_sources import fetch_news, fetch_prices
    INPUTS.mkdir(parents=True, exist_ok=True)
    for ticker, company in STOCKS.items():
        if (INPUTS / f"{ticker}.json").exists():
            continue  # keep saved inputs frozen; delete the file to fetch again
        try:
            news, prices = fetch_news(company), fetch_prices(ticker)
        except Exception as e:  # one bad feed should not lose the others
            print(f"{ticker}: skipped ({e})")
            continue
        (INPUTS / f"{ticker}.json").write_text(json.dumps(
            {"ticker": ticker, "company": company, "headlines": news,
             "prices": prices.to_json(date_format="iso")}), encoding="utf-8")
        print(f"{ticker}: {len(news)} headlines, {len(prices)} days to {prices.index[-1].date()}")


def run(code: Path, out: Path, model: str | None, only: list[str], nse: bool = False):
    sys.path.insert(0, str(code.resolve()))
    import pandas as pd
    from llm import LLM
    from war_room import WarRoom
    for f in sorted(INPUTS.glob("*.json")):
        if only and f.stem not in only:
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        prices = pd.read_json(io.StringIO(d["prices"]))
        start = time.time()
        extra = ()
        if nse:  # not part of the snapshot: use it on the day the snapshot was taken
            from nse_mcp import nse_facts
            extra = (nse_facts(d["ticker"]),)
        path = WarRoom(LLM(model), d["company"], d["ticker"], out_dir=str(out)).run(d["headlines"], prices, *extra)
        js = path.with_suffix(".json")
        result = json.loads(js.read_text(encoding="utf-8"))
        result["seconds"] = round(time.time() - start, 1)
        js.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"== {d['ticker']} done in {result['seconds']} s", flush=True)


def score(folders: list[Path]):
    """Audit saved runs with the current audit.py, so every version is judged by the same rules."""
    from audit import FALSE, audit_run
    print("| Run | Stock | Verdict | Opening → final | Sentiment | Rated | Numbers | False statements | Turns with one "
          "| Wrong source | Off-topic citations | Seconds |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for folder in folders:
        total = [0] * 7
        for f in sorted(folder.glob("*.json")):
            run_ = json.loads(f.read_text(encoding="utf-8"))
            ticker = next((t for t in STOCKS if f.name.startswith(t.replace(".", "_") + "_")), f.stem)
            reports = audit_run(run_, STOCKS.get(ticker, ""))
            wrong = [[i for i in r["issues"] if i["kind"] in FALSE] for r in reports.values()]
            source, off = (sum(i["kind"] == kind for r in reports.values() for i in r["issues"])
                           for kind in ("miscited", "off_topic"))
            stances = [run_["debate"][0]["content"].get("stance"), run_["debate"][-1]["content"].get("revised_stance")]
            row = [sum(r["numbers"] for r in reports.values()), sum(map(len, wrong)), sum(map(bool, wrong)),
                   len(reports), source, off, run_["seconds"]]
            total = [a + b for a, b in zip(total, row)]
            print(f"| {folder.name} | {ticker} | {run_['verdict'].get('verdict')} | {stances[0]} → {stances[1]} "
                  f"| {run_['sentiment']['weighted_sentiment']:+.2f} | {run_['sentiment']['rated']} | {row[0]} | {row[1]} "
                  f"| {row[2]}/{row[3]} | {source} | {off} | {row[6]:.0f} |")
        print(f"| **{folder.name}** | all | | | | | {total[0]} | {total[1]} | {total[2]}/{total[3]} | {total[4]} | {total[5]} | {total[6]:.0f} |")


def chart(out: Path, before: list[Path], after: list[Path]):
    """News sentiment per stock, before and after repeated headlines are merged."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def load(folders):
        found = {}
        for folder in folders:
            for f in sorted(folder.glob("*.json")):
                ticker = next((t for t in STOCKS if f.name.startswith(t.replace(".", "_") + "_")), None)
                if ticker:
                    found[ticker] = json.loads(f.read_text(encoding="utf-8"))["sentiment"]["weighted_sentiment"]
        return found

    old, new = load(before), load(after)
    tickers = sorted(old.keys() & new.keys(), key=lambda t: abs(new[t] - old[t]))
    ink, muted, grid = "#191919", "#666666", "#e7e7e7"
    fig, ax = plt.subplots(figsize=(8, 6), dpi=200)
    ys = range(len(tickers))
    ax.axvline(0, color="#c2c2c2", lw=1, zorder=1)
    ax.hlines(ys, [old[t] for t in tickers], [new[t] for t in tickers], color="#c2c2c2", lw=2, zorder=2)
    for data, color, marker, label in ((old, "#257de0", "o", "Every headline counted"),
                                       (new, "#f47230", "D", "Repeated stories merged")):
        ax.scatter([data[t] for t in tickers], ys, s=64, color=color, marker=marker, edgecolor="white",
                   linewidth=1.5, zorder=3, label=label)
    top = tickers[-1]
    for value, other in ((old[top], new[top]), (new[top], old[top])):
        ax.annotate(f"{value:+.2f}", (value, len(tickers) - 1), xytext=(-10 if value < other else 10, 0),
                    textcoords="offset points", ha="right" if value < other else "left", va="center",
                    color=ink, fontsize=9)
    ax.set_yticks(list(ys), [STOCKS[t] for t in tickers], color=ink, fontsize=9)
    ax.set_xlabel("Weighted news sentiment (-1 to +1)", color=muted, fontsize=9)
    ax.tick_params(length=0, colors=muted)
    ax.tick_params(axis="y", colors=ink)
    ax.grid(axis="x", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.margins(x=0.1)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.suptitle("One repeated story can flip the news score", x=0.02, ha="left", color=ink, fontsize=13, weight="bold")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 0.945), ncol=2,
               frameon=False, fontsize=9, labelcolor=muted)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"Chart: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("snapshot")
    r = sub.add_parser("run")
    r.add_argument("--code", type=Path, default=HERE, help="folder holding the war_room.py to run")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--model", default=None)
    r.add_argument("--only", nargs="*", default=[], help="tickers to run (default: all)")
    r.add_argument("--nse", action="store_true", help="add NSE facts (fetched now, so run it on the snapshot day)")
    s = sub.add_parser("score")
    s.add_argument("folders", type=Path, nargs="+")
    c = sub.add_parser("chart")
    c.add_argument("out", type=Path)
    c.add_argument("--before", type=Path, nargs="+", required=True)
    c.add_argument("--after", type=Path, nargs="+", required=True)
    args = ap.parse_args()
    if args.cmd == "snapshot":
        snapshot()
    elif args.cmd == "score":
        score(args.folders)
    elif args.cmd == "chart":
        chart(args.out, args.before, args.after)
    else:
        run(args.code, args.out, args.model, args.only, args.nse)


if __name__ == "__main__":
    main()
