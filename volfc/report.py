"""Turn results into a markdown summary, LaTeX tables and figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .measures import annualised_vol
from .models import BENCHMARK, all_models

ORDER = [m.name for m in all_models()]
GROUP = {m.name: m.group for m in all_models()}
# Validated categorical palette (slots 1-3) + neutrals.
BLUE, ORANGE, AQUA, GREY, INK, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b3", "#0b0b0b", "#52514e", "#e8e7e3"
HORIZON_NAME = {1: "1 day", 5: "1 week", 22: "1 month"}


def _period(preds: dict) -> str:
    p = next(iter(preds.values()))
    return f"{p.index.min():%b %Y} – {p.index.max():%b %Y}"


def _pivot(scores: pd.DataFrame, col: str) -> pd.DataFrame:
    t = scores.pivot_table(index="model", columns=["asset", "horizon"], values=col)
    return t.reindex(ORDER)


def _rel(scores: pd.DataFrame, a: str, b: str) -> float:
    """Average (over assets and horizons) of loss(a) / loss(b), on QLIKE."""
    t = scores.pivot_table(index=["asset", "horizon"], columns="model", values="qlike")
    return float((t[a] / t[b]).mean())


def _vs(ratio: float, other: str) -> str:
    pct = 100 * (1 - ratio)
    return f"{pct:.1f}% lower loss than {other}" if pct >= 0 else f"{-pct:.1f}% higher loss than {other}"


def headline(scores: pd.DataFrame, var: pd.DataFrame, pairs: pd.DataFrame) -> list[str]:
    """Plain-English findings, computed from the numbers (not hard-coded). Averages are over assets and horizons."""
    q = scores.groupby("model").qlike_vs_har.mean().reindex(ORDER)
    best = q.drop(BENCHMARK).idxmin()
    lines = [f"Best model on average (QLIKE): **{best}**, {_vs(_rel(scores, best, 'HAR (log)'), 'log-HAR')} "
             f"({_vs(q[best], 'HAR in levels')})."]
    gb = _rel(scores, "Gradient boosting (HAR inputs)", "HAR (log)")
    rf = _rel(scores, "Random forest (HAR inputs)", "HAR (log)")
    lines.append(f"Same inputs and same log target as log-HAR: gradient boosting {_vs(gb, 'log-HAR')}, random forest "
                 f"{_vs(rf, 'log-HAR')} → a flexible model alone "
                 f"{'did not help' if min(gb, rf) >= 0.99 else 'helped'}.")
    info = _rel(scores, "HAR + extra inputs (linear)", "HAR (log)")
    lines.append(f"Extra information in a linear model: {_vs(info, 'log-HAR')}.")
    both = _rel(scores, "Gradient boosting (all inputs)", "HAR + extra inputs (linear)")
    lines.append(f"Same extra information, flexible model: gradient boosting {_vs(both, 'the linear model')}.")
    sig = scores[(scores.model != BENCHMARK) & (scores.p_qlike < 0.05) & (scores.dm_qlike < 0)]
    n_cases = scores[["asset", "horizon"]].drop_duplicates().shape[0]
    by = sig.groupby("model").size().reindex(ORDER).dropna().astype(int)
    if len(by):
        lines.append("Significantly better than HAR (Diebold–Mariano, QLIKE, 5%): " +
                     ", ".join(f"{m} in {k}/{n_cases} cases" for m, k in by.items()) + ".")
    else:
        lines.append("No model beats HAR significantly (Diebold–Mariano, QLIKE, 5%) in any case.")
    direct = []
    for (a, b), g in pairs.groupby(["model", "against"], sort=False):
        better, worse = ((g.p < 0.05) & (g.dm < 0)).sum(), ((g.p < 0.05) & (g.dm > 0)).sum()
        direct.append(f"{a} vs {b}: better in {better}/{len(g)}, worse in {worse}/{len(g)}")
    lines.append("Direct tests (Diebold–Mariano, QLIKE, significant at 5%): " + "; ".join(direct) + ".")
    in_set = scores[scores.mcs_p >= 0.10].groupby("model").size().reindex(ORDER).dropna().astype(int)
    lines.append("In the 90% Model Confidence Set (QLIKE): " +
                 ", ".join(f"{m} in {k}/{n_cases} cases" for m, k in in_set.items()) + ".")
    m = scores[scores.model == best].groupby("asset").mse_vs_har
    lines.append(f"MSE is less clear-cut: the MSE of {best} relative to HAR is " +
                 ", ".join(f"{g.min():.2f}–{g.max():.2f} on the {a}" for a, g in m) + " (above 1 = worse).")
    fhs = var[var.method == "Filtered historical"]
    tail = []
    for a, g in fhs.groupby("asset", sort=False):
        tail.append(f"{a}: {(g.kupiec_p < 0.05).sum()}/{len(g)} fail the Kupiec test and "
                    f"{(g.independence_p < 0.05).sum()}/{len(g)} the independence test "
                    f"({g.consecutive.min()}–{g.consecutive.max()} pairs of consecutive breaches), "
                    f"{(g.dq_p < 0.05).sum()}/{len(g)} the dynamic quantile test, "
                    f"{(g.es_p < 0.05).sum()}/{len(g)} the Expected Shortfall test")
    lines.append("99% VaR with filtered historical simulation, all models: " + "; ".join(tail) + ".")
    return lines


def summary_markdown(scores, var, pairs, preds, source) -> str:
    label = "S&P 500 & NASDAQ, arch bundled data" if source == "bundled" else "Yahoo Finance"
    out = [f"# Volatility forecasting results ({label})",
           "", f"Out-of-sample period: {_period(preds)}. Target: average Garman–Klass daily variance over the next "
           "h days. Loss ratios < 1 = better than HAR. DM = Diebold–Mariano statistic vs HAR "
           "(negative = better), * p<0.05.", "", "## Key findings", ""]
    out += [f"- {line}" for line in headline(scores, var, pairs)]
    for metric, col in (("QLIKE", "qlike_vs_har"), ("MSE", "mse_vs_har")):
        t = _pivot(scores, col)
        p = _pivot(scores, "p_qlike" if metric == "QLIKE" else "p_mse")
        d = _pivot(scores, "dm_qlike" if metric == "QLIKE" else "dm_mse")
        out += ["", f"## {metric} loss relative to HAR", "",
                "| Model | " + " | ".join(f"{a} {HORIZON_NAME.get(h, h)}" for a, h in t.columns) + " |",
                "|---|" + "---|" * len(t.columns)]
        for m in t.index:
            cells = []
            for c in t.columns:
                star = "*" if (p.loc[m, c] < 0.05 and d.loc[m, c] < 0) else ("†" if p.loc[m, c] < 0.05 else "")
                cells.append(f"{t.loc[m, c]:.3f}{star}")
            out.append(f"| {m} | " + " | ".join(cells) + " |")
    t = _pivot(scores, "mcs_p")
    out += ["", "## Model Confidence Set p-values (QLIKE; 0.10 or more = in the 90% set)", "",
            "| Model | " + " | ".join(f"{a} {HORIZON_NAME.get(h, h)}" for a, h in t.columns) + " |",
            "|---|" + "---|" * len(t.columns)]
    out += [f"| {m} | " + " | ".join(f"{v:.3f}" for v in t.loc[m]) + " |" for m in t.index]
    out += ["", "* significantly better than HAR, † significantly worse (5%).", "",
            "## 99% one-day Value-at-Risk backtest", "",
            "| Asset | Model | Method | Breaches / days | Rate (target 1%) | Kupiec p | Consecutive pairs "
            "| Independence p | Dynamic quantile p | ES p |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in var.iterrows():
        out.append(f"| {r.asset} | {r.model} | {r.method} | {r.breaches}/{r.days} | {100 * r.breach_rate:.2f}% | "
                   f"{r.kupiec_p:.3f} | {r.consecutive} | {r.independence_p:.3f} | {r.dq_p:.3f} | {r.es_p:.3f} |")
    return "\n".join(out) + "\n"


def _tex(s: str) -> str:
    return s.replace("&", r"\&").replace("%", r"\%").replace("–", "--")


def _loss_table(scores, metric: str) -> str:
    """LaTeX table of the loss relative to HAR; metric is "qlike" or "mse"."""
    t, p, d = (_pivot(scores, c) for c in (f"{metric}_vs_har", f"p_{metric}", f"dm_{metric}"))
    mcs = _pivot(scores, "mcs_p")
    cols = list(t.columns)
    lines = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             " & " + " & ".join(_tex(f"{a.split()[0]} {HORIZON_NAME.get(h, h)}") for a, h in cols) + r" \\",
             r"\midrule"]
    group = None
    for m in t.index:
        if GROUP[m] != group:
            group = GROUP[m]
            lines.append(r"\multicolumn{" + str(len(cols) + 1) + r"}{l}{\textit{" + _tex(group) + r"}} \\")
        cells = []
        for c in cols:
            v = f"{t.loc[m, c]:.3f}"
            if p.loc[m, c] < 0.05:
                v = (r"\textbf{" + v + "}") if d.loc[m, c] < 0 else (v + r"$^\dagger$")
            if metric == "qlike" and mcs.loc[m, c] >= 0.10:
                v += r"$^\star$"
            cells.append(v)
        lines.append(r"\quad " + _tex(m) + " & " + " & ".join(cells) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def write_latex_tables(scores, var, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for metric in ("qlike", "mse"):
        (folder / f"{metric}.tex").write_text(_loss_table(scores, metric))

    v = var[var.model.isin([BENCHMARK, "GJR-GARCH (asymmetric)", "HAR + extra inputs (linear)",
                            "Gradient boosting (all inputs)", "EWMA (RiskMetrics)"])]
    lines = [r"\begin{tabular}{lccccccc}", r"\toprule",
             r" & & & Kupiec & Consec. & Indep. & DQ & ES \\",
             r"Model & Breaches & Rate & $p$ & pairs & $p$ & $p$ & $p$ \\"]
    for (asset, method), g in v.groupby(["asset", "method"], sort=False):
        lines += [r"\midrule", r"\multicolumn{8}{l}{\textit{" + _tex(f"{asset}, {method.lower()} quantile") + r"}} \\"]
        for _, r in g.iterrows():
            lines.append(rf"\quad {_tex(r.model)} & {r.breaches}/{r.days} & {100 * r.breach_rate:.2f}\% & "
                         f"{r.kupiec_p:.3f} & {r.consecutive} & {r.independence_p:.3f} & {r.dq_p:.3f} & "
                         f"{r.es_p:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (folder / "var.tex").write_text("\n".join(lines) + "\n")


def write_ratio_table(rows: pd.DataFrame, path: Path) -> None:
    """Rows of QLIKE ratios between two models. Columns: block, label, asset, horizon, qlike_ratio, dm, p."""
    cols = sorted(rows[["asset", "horizon"]].drop_duplicates().itertuples(index=False, name=None))
    lines = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             " & " + " & ".join(_tex(f"{a.split()[0]} {HORIZON_NAME.get(h, h)}") for a, h in cols) + r" \\",
             r"\midrule"]
    for block, g in rows.groupby("block", sort=False):
        lines.append(r"\multicolumn{" + str(len(cols) + 1) + r"}{l}{\textit{" + _tex(block) + r"}} \\")
        for label, k in g.groupby("label", sort=False):
            k = k.set_index(["asset", "horizon"])
            cells = []
            for c in cols:
                v = f"{k.loc[c, 'qlike_ratio']:.3f}"
                if k.loc[c, "p"] < 0.05:
                    v = (r"\textbf{" + v + "}") if k.loc[c, "dm"] < 0 else (v + r"$^\dagger$")
                cells.append(v)
            lines.append(r"\quad " + _tex(label) + " & " + " & ".join(cells) + r" \\")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def write_figures(scores, preds, folder: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})

    # 1) Forecast vs realised volatility, first asset, 1-day horizon.
    asset = next(iter(preds))[0]
    p = preds[(asset, 1)]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.plot(p.index, annualised_vol(p.target.rolling(5).mean()), color=GREY, lw=1, label="Realised (5-day avg)")
    ax.plot(p.index, annualised_vol(p[BENCHMARK]), color=BLUE, lw=1.2, label="HAR forecast")
    ax.plot(p.index, annualised_vol(p["GJR-GARCH (asymmetric)"]), color=ORANGE, lw=1.2, label="GJR-GARCH forecast")
    ax.set_ylabel("annualised volatility (%)", color=INK2)
    ax.set_title(f"{asset}: one-day-ahead volatility forecasts vs realised", loc="left", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(folder / "forecast_vs_realised.pdf")
    fig.savefig(folder / "forecast_vs_realised.png", dpi=160)
    plt.close(fig)

    # 2) QLIKE relative to HAR, averaged over assets, by horizon.
    # The 1-year historical mean is far off the scale (see table), so it is left out of the chart.
    q = (scores.groupby(["model", "horizon"]).qlike_vs_har.mean().unstack().reindex(ORDER)
         .drop([BENCHMARK, "Historical mean (1 year)"]))
    hs = list(q.columns)
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    y = np.arange(len(q))
    step = 0.22
    for i, (h, col) in enumerate(zip(hs, (BLUE, ORANGE, AQUA), strict=False)):
        ax.scatter(q[h], y + (i - (len(hs) - 1) / 2) * step, s=34, color=col, zorder=3,
                   label=HORIZON_NAME.get(h, f"{h} days"))
    ax.axvline(1, color=INK2, lw=1)
    ax.text(1.005, -0.75, "HAR = 1", color=INK2, fontsize=8, va="bottom")
    ax.set_yticks(y, q.index)
    ax.invert_yaxis()
    ax.set_xlabel("QLIKE loss relative to HAR (lower = better)", color=INK2)
    ax.set_xlim(min(0.85, q.min().min() - 0.03), max(1.2, q.max().max() + 0.03))
    ax.legend(frameon=False, fontsize=8, title="horizon", title_fontsize=8, loc="upper right")
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(folder / "qlike_ratios.pdf")
    fig.savefig(folder / "qlike_ratios.png", dpi=160)
    plt.close(fig)
