r"""Publication figures, tables and significance tests from a results folder.

Usage:
    python 03_make_figures.py                       # latest results folder
    python 03_make_figures.py results/zomato_10k_20261211_140000

Writes into <results folder>\paper\ :
    Fig_metrics.png/.pdf        nDCG@10, P@10, MAP@10, query time per method (mean +- SD)
    Fig_speed_quality.png/.pdf  query time vs nDCG@10 (trade-off)
    Fig_convergence.png/.pdf    Fossa vs GA vs PSO best fitness vs evaluations (real curves)
    Fig_selection.png/.pdf      how often each feature block was selected
    Fig_preprocessing.png/.pdf  record counts through preprocessing
    Table_main.csv              mean +- SD for every method and metric
    Table_clustering.csv        silhouette, Davies-Bouldin, Calinski-Harabasz, eps, clusters
    Table_stats.csv             Friedman test + Wilcoxon (FSCRS vs each method, Holm-corrected)
"""
import glob, json, os, sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import config

FSCRS = "FSCRS (Fossa-DBSCAN)"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"      # validated categorical slots 1-3
GREY, INK, INK2 = "#9aa0a6", "#1f1f1f", "#5f6368"
OPT_STYLE = {"Fossa": (BLUE, "-"), "GA": (ORANGE, "--"), "PSO": (AQUA, ":")}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 600, "savefig.bbox": "tight",
})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)


def latest_results():
    folders = sorted(glob.glob(os.path.join(config.RESULTS_DIR, "*_*")), key=os.path.getmtime)
    folders = [f for f in folders if os.path.exists(os.path.join(f, "per_query.csv"))]
    if not folders:
        raise SystemExit("No results folder found - run 02_run_experiments.py first.")
    return folders[-1]


def run_level(per_q):
    return per_q.groupby(["method", "run"]).mean(numeric_only=True).reset_index()


def fig_metrics(rl, out):
    panels = [("nDCG@k", "nDCG@10"), ("P@k", "Precision@10"), ("AP@k", "MAP@10"),
              ("time_ms", "Query time (ms)")]
    order = rl.groupby("method")["nDCG@k"].mean().sort_values().index.tolist()
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 3.0), sharey=True)
    for ax, (col, label) in zip(axes, panels):
        g = rl.groupby("method")[col].agg(["mean", "std"]).reindex(order)
        colors = [BLUE if m == FSCRS else GREY for m in order]
        ax.barh(range(len(order)), g["mean"], xerr=g["std"].fillna(0), color=colors,
                height=0.62, error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 2})
        ax.set_title(label, color=INK)
        ax.grid(axis="y", visible=False)
        for i, (v, sd) in enumerate(zip(g["mean"], g["std"].fillna(0))):
            if order[i] == FSCRS:
                ax.text(v + sd, i, f"  {v:.3f}" if col != "time_ms" else f"  {v:.2f}",
                        va="center", ha="left", fontsize=8, color=INK)
        ax.set_xlim(0, (g["mean"] + g["std"].fillna(0)).max() * 1.35)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(order)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "Fig_metrics")


def fig_speed_quality(rl, out):
    g = rl.groupby("method")[["time_ms", "nDCG@k"]].mean()
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    # label offsets (points) chosen so neighbouring methods do not overlap
    offsets = {FSCRS: (0, -13, "center"), "GA-DBSCAN": (5, 4, "left"),
               "PSO-DBSCAN": (6, -3, "left"), "KMeans-All": (5, -12, "left"),
               "DBSCAN-All": (-4, 7, "right"), "BM25": (5, -9, "left"),
               "FullScan-All": (0, 8, "center"), "FullScan-Fossa": (5, 4, "left")}
    g = g.loc[[m for m in g.index if m != FSCRS] + ([FSCRS] if FSCRS in g.index else [])]   # FSCRS drawn on top
    for m, r in g.iterrows():
        c = BLUE if m == FSCRS else GREY
        ax.scatter(r["time_ms"], r["nDCG@k"], s=36, color=c, edgecolor="white", linewidth=1.5,
                   zorder=5 if m == FSCRS else 3)
        dx, dy, ha = offsets.get(m, (5, 4, "left"))
        ax.annotate(m.replace(" (Fossa-DBSCAN)", ""), (r["time_ms"], r["nDCG@k"]), ha=ha,
                    xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK)
    ax.margins(x=0.15, y=0.08)
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    lo, hi = g["time_ms"].min() / 1.3, g["time_ms"].max() * 1.3
    ticks = [t for t in [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50] if lo <= t <= hi]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Mean query time (ms, log scale)")
    ax.set_ylabel("nDCG@10")
    save(fig, out, "Fig_speed_quality")


def fig_convergence(conv, out):
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for opt, (c, ls) in OPT_STYLE.items():
        d = conv[conv.optimiser == opt].pivot_table(index="nfe", columns="run", values="best_fitness")
        d = d.ffill()
        mean, sd = d.mean(axis=1), d.std(axis=1).fillna(0)
        ax.plot(mean.index, mean, color=c, ls=ls, lw=2, label=opt)
        ax.fill_between(mean.index, mean - sd, mean + sd, color=c, alpha=0.12, lw=0)
    # zoom to where the curves still change; all runs are flat after this point
    last_change = max(g[g.best_fitness > g.best_fitness.min() + 1e-12].nfe.max() or 0
                      for _, g in conv.groupby(["optimiser", "run"]))
    ax.set_xlim(0, last_change * 1.15)
    ax.set_xlabel(f"Fitness evaluations (budget {conv.nfe.max():,}; flat after {last_change:,})")
    ax.set_ylabel("Best fitness (lower is better)")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, out, "Fig_convergence")


def fig_selection(sel, out):
    from fscrs.features import BLOCK_NAMES
    freq = pd.DataFrame(0.0, index=list(OPT_STYLE), columns=BLOCK_NAMES)
    for _, r in sel.iterrows():
        for b in str(r["blocks"]).split(";"):
            if b in freq.columns:
                freq.loc[r["optimiser"], b] += 1
    freq = freq / sel.groupby("optimiser").size().reindex(freq.index).values[:, None]
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#9dc8f7", "#257de0", "#0e3d7e"])
    im = ax.imshow(freq.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(BLOCK_NAMES))); ax.set_xticklabels(BLOCK_NAMES, rotation=40, ha="right")
    ax.set_yticks(range(len(freq.index))); ax.set_yticklabels(freq.index)
    ax.grid(False)
    for i in range(freq.shape[0]):
        for j in range(freq.shape[1]):
            v = freq.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.55 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Selection frequency", fontsize=8)
    save(fig, out, "Fig_selection")


def fig_preprocessing(prep, out):
    steps = [("Raw rows", prep["raw_rows"]),
             ("Malformed rows removed", prep["after_malformed_removed"]),
             ("Missing key fields removed", prep["after_missing_key_fields"]),
             ("Duplicate listings merged", prep["unique_restaurants"])]
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    ax.barh(range(len(steps))[::-1], [s[1] for s in steps], color=BLUE, height=0.6)
    ax.set_yticks(range(len(steps))[::-1]); ax.set_yticklabels([s[0] for s in steps])
    for i, (_, v) in zip(range(len(steps))[::-1], steps):
        ax.text(v, i, f" {v:,}", va="center", fontsize=8, color=INK)
    ax.set_xlabel("Records")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, steps[0][1] * 1.18)
    save(fig, out, "Fig_preprocessing")


def tables(per_q, rl, clus, out):
    cols = ["P@k", "R@k", "F1@k", "AP@k", "nDCG@k", "time_ms", "candidates_scored"]
    g = rl.groupby("method")[cols].agg(["mean", "std"])
    t = pd.DataFrame({c: [f"{g.loc[m, (c, 'mean')]:.4f} ± {np.nan_to_num(g.loc[m, (c, 'std')]):.4f}"
                          for m in g.index] for c in cols}, index=g.index)
    t = t.loc[g[("nDCG@k", "mean")].sort_values(ascending=False).index]
    t.columns = ["P@10", "R@10", "F1@10", "MAP@10", "nDCG@10", "Query time (ms)", "Records scored"]
    t.to_csv(os.path.join(out, "Table_main.csv"), encoding="utf-8-sig")

    if len(clus):
        keep = [c for c in ["silhouette", "silhouette_non_noise", "davies_bouldin", "calinski_harabasz",
                            "n_clusters", "noise_fraction", "eps", "min_samples", "k"] if c in clus]
        clus.groupby("method")[keep].agg(["mean", "std"]).round(4).to_csv(
            os.path.join(out, "Table_clustering.csv"), encoding="utf-8-sig")

    rows = []
    runs = rl.run.nunique()
    if runs >= 2:
        piv = rl.pivot(index="run", columns="method", values="nDCG@k").dropna(axis=1)
        if piv.shape[1] >= 3:
            chi, p = stats.friedmanchisquare(*[piv[c] for c in piv.columns])
            rows.append({"test": "Friedman (run-level nDCG@10, all methods)", "comparison": "all",
                         "statistic": chi, "p_value": p, "n": runs})
    base = per_q[per_q.method == FSCRS].set_index(["run", "query"])["nDCG@k"]
    wil = []
    for m in per_q.method.unique():
        if m == FSCRS:
            continue
        other = per_q[per_q.method == m].set_index(["run", "query"])["nDCG@k"]
        a, b = base.align(other, join="inner")
        if (a - b).abs().sum() == 0:
            wil.append({"comparison": f"FSCRS vs {m}", "statistic": np.nan, "p_value": 1.0,
                        "n": len(a), "mean_diff": 0.0})
            continue
        s, p = stats.wilcoxon(a, b)
        wil.append({"comparison": f"FSCRS vs {m}", "statistic": s, "p_value": p, "n": len(a),
                    "mean_diff": float((a - b).mean())})
    wil = sorted(wil, key=lambda r: r["p_value"])                # Holm correction
    for i, r in enumerate(wil):
        r["p_holm"] = min(1.0, max(r["p_value"] * (len(wil) - i),
                                   wil[i - 1]["p_holm"] if i else 0))
        r["test"] = "Wilcoxon signed-rank (per-query nDCG@10)"
    pd.DataFrame(rows + wil).to_csv(os.path.join(out, "Table_stats.csv"), index=False)
    return t


def table_convergence(conv, sel, out):
    """Evaluations each optimiser needed to reach its final best fitness."""
    rows = []
    for (opt, run), g in conv.groupby(["optimiser", "run"]):
        fin = g.best_fitness.min()
        rows.append({"optimiser": opt, "run": run, "final_fitness": fin,
                     "nfe_to_best": int(g[g.best_fitness <= fin + 1e-12].nfe.min())})
    r = pd.DataFrame(rows)
    piv = r.pivot(index="run", columns="optimiser", values="nfe_to_best")
    summ = piv.agg(["mean", "std", "median", "min", "max"]).T.round(1)
    summ["identical_final_subset_all_runs"] = sel.groupby("run")["blocks"].nunique().eq(1).all()
    tests = []
    if piv.shape[1] >= 3 and len(piv) >= 2:
        chi, p = stats.friedmanchisquare(*[piv[c] for c in piv.columns])
        tests.append({"test": "Friedman (NFE to best)", "statistic": chi, "p_value": p})
    for o in [c for c in piv.columns if c != "Fossa"]:
        if (piv["Fossa"] - piv[o]).abs().sum() > 0:
            st, p = stats.wilcoxon(piv["Fossa"], piv[o])
            tests.append({"test": f"Wilcoxon Fossa vs {o} (NFE to best)", "statistic": st, "p_value": p})
    summ.to_csv(os.path.join(out, "Table_convergence.csv"), encoding="utf-8-sig")
    pd.DataFrame(tests).to_csv(os.path.join(out, "Table_convergence_tests.csv"), index=False)
    print(summ.to_string()); print(pd.DataFrame(tests).to_string())


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else latest_results()
    out = os.path.join(folder, "paper")
    os.makedirs(out, exist_ok=True)
    per_q = pd.read_csv(os.path.join(folder, "per_query.csv"))
    rl = run_level(per_q)
    clus = pd.read_csv(os.path.join(folder, "clustering.csv"))
    sel = pd.read_csv(os.path.join(folder, "selection.csv"))
    conv = pd.read_csv(os.path.join(folder, "convergence.csv"))
    prep = json.load(open(os.path.join(folder, "preprocessing.json")))

    fig_metrics(rl, out)
    fig_speed_quality(rl, out)
    fig_convergence(conv, out)
    fig_selection(sel, out)
    fig_preprocessing(prep, out)
    t = tables(per_q, rl, clus, out)
    table_convergence(conv, sel, out)
    pd.set_option("display.width", 220)
    print(t.to_string())
    print(f"\nFigures and tables written to {out}")


if __name__ == "__main__":
    main()
