"""Build the LaTeX tables and figures of the paper from the raw result files.

Tables are emitted with %-formatting (not f-strings) so that LaTeX braces stay
literal and the generated files can be inspected easily.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

DATASETS = ["scifact", "nfcorpus", "arguana", "scidocs", "fiqa"]
PRETTY = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "scidocs": "SCIDOCS",
          "arguana": "ArguAna", "fiqa": "FiQA"}
METHODS = [("concat", "Concat.\\ top-$m$"), ("concat_pack", "Concat.\\ + pack"),
           ("uniform", "DAP (uniform)"), ("uniform_dedup", "DAP (dedup)"),
           ("knee", "DAP (knee)"), ("oracle_alloc", "DAP (oracle alloc.)")]


def load_dap(results_dir: str, nf: int = 2) -> dict:
    out = {}
    for d in DATASETS:
        p = os.path.join(results_dir, "dap%d_%s.json" % (nf, d))
        if os.path.exists(p):
            with open(p) as fh:
                out[d] = json.load(fh)
    return out


def dataset_stats(data_dir: str) -> dict:
    stats = {}
    for d in DATASETS:
        corpus = os.path.join(data_dir, d, "corpus.jsonl")
        if not os.path.exists(corpus):
            continue
        n_docs = sum(1 for _ in open(corpus))
        qrels = os.path.join(data_dir, d, "qrels", "test.tsv")
        q, docs = set(), set()
        if os.path.exists(qrels):
            for line in open(qrels):
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3 and parts[0] != "query-id":
                    q.add(parts[0])
                    docs.add(parts[1])
        stats[d] = {"n_docs": n_docs, "n_queries": len(q), "n_qrels": len(docs)}
    return stats


def write(path: str, text: str) -> None:
    with open(path, "w") as fh:
        fh.write(text)


# --------------------------------------------------------------------------- tables
def table_datasets(stats: dict, dap: dict, path: str) -> None:
    rows = []
    for d in [x for x in DATASETS if x in dap and x in stats]:
        s = stats[d]
        rows.append(r"%s & %s & %s & %d & %s \\" % (
            PRETTY[d], format(s["n_docs"], ","), format(s["n_queries"], ","),
            dap[d]["n_requests"], format(s["n_qrels"], ",")))
    tex = (r"""\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3.0pt}
\begin{tabular}{@{}lrrrr@{}}
\toprule
Collection & \#Entries & \#Queries & \#Requests & \#Judged \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Collections used in the study. \#Requests is the number of two-aspect
composite requests sampled from each collection; \#Judged is the number of distinct
passages that carry a relevance judgement.}
\label{tab:datasets}
\end{table}
""")
    write(path, tex)


def rel_gain(dap: dict, key: str, base: str, m: int, lv: str) -> float:
    """Ratio of macro-averaged scores (not a mean of per-collection ratios, which is
    unstable when a collection's reachable ceiling is close to zero)."""
    bs, vs = [], []
    for d in dap:
        bs.append(dap[d]["levels"][lv]["%s-%d" % (base, m)].get("er_norm", 0))
        vs.append(dap[d]["levels"][lv]["%s-%d" % (key, m)].get("er_norm", 0))
    b, v = float(np.mean(bs)), float(np.mean(vs))
    return (v - b) / b if b > 1e-6 else 0.0


def table_main(dap: dict, path: str, m_show=(2, 3, 5)) -> None:
    n = len(m_show)
    rows = []
    for key, label in METHODS:
        cells = []
        for lv in ("dups=0", "dups=3"):
            for m in m_show:
                vals = [dap[d]["levels"][lv]["%s-%d" % (key, m)].get("er_norm",
                        dap[d]["levels"][lv]["%s-%d" % (key, m)]["er"]) for d in dap]
                cells.append("%.3f" % np.mean(vals))
        g0 = rel_gain(dap, key, "concat", 3, "dups=0") * 100
        g3 = rel_gain(dap, key, "concat", 3, "dups=3") * 100
        rows.append("%s & %s & %+.0f\\%% & %+.0f\\%% \\\\" % (label, " & ".join(cells), g0, g3))
    hdr = " & ".join("$m{=}%d$" % m for m in m_show)
    head = ("& \\multicolumn{%d}{c}{No duplication ($c=0$)} & "
            "\\multicolumn{%d}{c}{Heavy duplication ($c=3$)} & "
            "\\multicolumn{2}{c}{$\\Delta$ at $m{=}3$} \\\\" % (n, n))
    cmid = ("\\cmidrule(lr){%d-%d} \\cmidrule(lr){%d-%d} \\cmidrule(lr){%d-%d}"
            % (1, n, n + 1, 2 * n, 2 * n + 1, 2 * n + 2))
    tex = (r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{4.6pt}
\begin{tabular}{@{}l""" + "r" * (2 * n) + r"""rr@{}}
\toprule
""" + head + "\n" + cmid + r"""
Method & """ + hdr + " & " + hdr + r""" & $c{=}0$ & $c{=}3$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Evidence recall (ER) for two-aspect requests at three budgets, macro-averaged
over the collections, and relative gain over concatenated top-$m$ at $m=3$. $c$ is the
number of near-duplicate copies injected per memory entry. Absolute ER is bounded by how
much of each aspect's evidence the 100-deep list reaches, which differs across collections;
per-collection values are in Table~\ref{tab:perds}.}
\label{tab:main}
\end{table*}
""")
    write(path, tex)


def table_acov(dap: dict, path: str, m: int = 3) -> None:
    rows = []
    for key, label in METHODS:
        cells = []
        for lv in ("dups=0", "dups=3"):
            vals = [dap[d]["levels"][lv]["%s-%d" % (key, m)]["aspect_cov"] for d in dap]
            cells.append("%.3f" % np.mean(vals))
        rows.append("%s & %s & %s \\\\" % (label, cells[0], cells[1]))
    tex = (r"""\begin{table}[t]
\centering
\small
\begin{tabular}{@{}lrr@{}}
\toprule
Method ($m=""" + str(m) + r"""$) & AspectCov ($c=0$) & AspectCov ($c=3$) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Aspect coverage: fraction of the request's aspects that receive at least one
relevant passage, macro-averaged over collections.}
\label{tab:acov}
\end{table}
""")
    write(path, tex)


def table_perds(dap: dict, path: str, m: int = 3) -> None:
    ds = [d for d in DATASETS if d in dap]
    blocks = []
    for lv, name in (("dups=0", "$c=0$"), ("dups=3", "$c=3$")):
        rows = []
        ceil = []
        for d in ds:
            e = dap[d]["levels"][lv]["concat-%d" % m]
            ceil.append("%.2f" % (e["er"] / e["er_norm"]) if e.get("er_norm") else "--")
        rows.append("ceiling & %s & %.2f \\\\" % (
            " & ".join(ceil), np.mean([float(x) if x != "--" else 0 for x in ceil])))
        for key, label in [("concat", "concat top-$m$"), ("concat_pack", "concat+pack"),
                           ("uniform", "DAP uniform"), ("uniform_dedup", "DAP dedup")]:
            cells = ["%.3f" % dap[d]["levels"][lv]["%s-%d" % (key, m)]["er"] for d in ds]
            avg = np.mean([dap[d]["levels"][lv]["%s-%d" % (key, m)]["er"] for d in ds])
            rows.append("%s & %s & %.3f \\\\" % (label, " & ".join(cells), avg))
        blocks.append("\\multicolumn{%d}{l}{%s} \\\\\n" % (len(ds) + 2, name) + "\n".join(rows))
    tex = (r"""\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}l""" + "r" * (len(ds) + 1) + r"""@{}}
\toprule
 & """ + " & ".join(PRETTY[d] for d in ds) + r""" & Avg. \\
 & """ + " & ".join(["ER@%d" % m] * len(ds)) + r""" & \\
\midrule
""" + "\n\\midrule\n".join(blocks) + r"""
\bottomrule
\end{tabular}
\caption{Per-collection raw evidence recall at $m=""" + str(m) + r"""$, with the ceiling
$|G\cap\mathrm{pool}|/|G|$ (the share of relevant passages that any selector could reach inside
the union of the aspect top-100 lists). Absolute ER is bounded by the ceiling, which varies by
more than an order of magnitude across collections; the ordering of methods does not.}
\label{tab:perds}
\end{table}
""")
    write(path, tex)


def table_depth(dm: dict, path: str) -> None:
    ds = [d for d in DATASETS if d in dm]
    grid = [5, 10, 20, 50, 100]
    rows = []
    for k in grid:
        vals = [dm[d]["fixed_er"][str(k)] for d in ds]
        rows.append("$k=%d$ & %s & %.3f \\\\" % (k, " & ".join("%.3f" % v for v in vals),
                                                 np.mean(vals)))
    adapt = [dm[d]["adaptive_er"] for d in ds]
    dep = [dm[d]["adaptive_depth"] for d in ds]
    rows.append("\\midrule")
    rows.append("AER-Depth & %s & %.3f \\\\" % (" & ".join("%.3f" % v for v in adapt),
                                                np.mean(adapt)))
    rows.append("\\quad mean depth & %s & %.1f \\\\" % (" & ".join("%.1f" % v for v in dep),
                                                        np.mean(dep)))
    tex = (r"""\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}l""" + "r" * (len(ds) + 1) + r"""@{}}
\toprule
 & """ + " & ".join(PRETTY[d] for d in ds) + r""" & Avg. \\
Retrieval depth & """ + " & ".join(["ER@5"] * len(ds)) + r""" & ER@5 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Depth saturation on single-aspect queries: evidence recall of a five-slot pack
drawn from a ranking truncated at depth $k$. Beyond $k\approx10$ returns are flat, and on
three collections they are negative because deeper candidates displace relevant ones.
The last rows are the adaptive-depth policy of Section~\ref{sec:depth}.}
\label{tab:depth}
\end{table}
""")
    write(path, tex)


def table_knee(dm: dict, path: str) -> None:
    ds = [d for d in DATASETS if d in dm]
    rows = ["%s & %.2f & %.2f & %.1f & %.1f & %.1f \\\\" % (
        PRETTY[d], dm[d]["spearman"], dm[d]["r2"], dm[d]["mae"],
        dm[d]["adaptive_depth"], dm[d]["oracle_depth"]) for d in ds]
    tex = (r"""\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3.0pt}
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Collection & $\rho$ & $R^2$ & MAE & $\hat{k}$ & $k^\star$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Predicting the knee of the recall--depth curve from label-free query features
with 5-fold cross-fitting. The predictor gets the average depth roughly right but explains
almost no per-query variance ($R^2\approx0$), which is why the system does not rely on
per-query depth.}
\label{tab:knee}
\end{table}
""")
    write(path, tex)


def table_alloc(dap: dict, path: str, m: int = 3) -> None:
    rows = []
    for key, label in [("uniform", "Uniform"), ("knee", "Knee-proportional"),
                       ("oracle_alloc", "Oracle (gold counts)")]:
        cells = ["%.3f" % np.mean([dap[d]["levels"][lv]["%s-%d" % (key, m)]["er"] for d in dap])
                 for lv in ("dups=0", "dups=3")]
        rows.append("%s & %s & %s \\\\" % (label, cells[0], cells[1]))
    tex = (r"""\begin{table}[t]
\centering
\small
\begin{tabular}{@{}lrr@{}}
\toprule
Allocation of $m=""" + str(m) + r"""$ slots & $c=0$ & $c=3$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Allocation policy is second order: uniform splitting is within noise of an oracle
that splits the budget by the true number of relevant passages, and of a policy driven by the
predicted per-aspect knee. Macro-averaged evidence recall.}
\label{tab:alloc}
\end{table}
""")
    write(path, tex)


def table_tfidf(results_dir: str, path: str, m: int = 3) -> None:
    dap = {}
    for d in DATASETS:
        p = os.path.join(results_dir, "dap2_%s_tfidf.json" % d)
        if os.path.exists(p):
            with open(p) as fh:
                dap[d] = json.load(fh)
    if not dap:
        write(path, "% second-retriever table not generated yet\n")
        return
    ds = [d for d in DATASETS if d in dap]
    rows = []
    for lv, name in (("dups=0", "$c=0$"), ("dups=3", "$c=3$")):
        for key, label in [("concat", "concat top-$m$"), ("uniform", "DAP uniform"),
                           ("uniform_dedup", "DAP dedup")]:
            cells = ["%.3f" % dap[d]["levels"][lv]["%s-%d" % (key, m)]["er"] for d in ds]
            avg = np.mean([dap[d]["levels"][lv]["%s-%d" % (key, m)]["er"] for d in ds])
            rows.append("%s & %s & %s & %.3f \\\\" % (name, label, " & ".join(cells), avg))
    tex = (r"""\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}ll""" + "r" * (len(ds) + 1) + r"""@{}}
\toprule
 & & """ + " & ".join(PRETTY[d] for d in ds) + r""" & Avg. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Second first-stage retriever (sublinear TF-IDF cosine, flat score lists), ER at
$m=""" + str(m) + r"""$. The assembly procedure is unchanged and no hyper-parameter is
re-tuned.}
\label{tab:tfidf}
\end{table}
""")
    write(path, tex)


# --------------------------------------------------------------------------- figures
def figures(dap: dict, dm: dict, fig_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 220, "axes.linewidth": 0.7})
    ms = [2, 3, 4, 5, 6]
    style = {"concat": ("Concat. top-$m$", "o", "#909090", "--"),
             "uniform": ("DAP (uniform)", "s", "#3b75af", "-"),
             "uniform_dedup": ("DAP (dedup)", "^", "#c0392b", "-")}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35), sharey=True)
    for ax, lv, title in zip(axes, ("dups=0", "dups=3"),
                             ("curated memory ($c=0$)", "redundant memory ($c=3$)")):
        for key, (label, marker, color, ls) in style.items():
            ys = [np.mean([dap[d]["levels"][lv]["%s-%d" % (key, m)]["er"] for d in dap]) for m in ms]
            ax.plot(ms, ys, marker=marker, color=color, ls=ls, label=label, ms=4, lw=1.2)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("passage budget $m$")
        ax.set_xticks(ms)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("evidence recall")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "budget_curve.pdf"), bbox_inches="tight")
    plt.close(fig)

    ds = [d for d in DATASETS if d in dm]
    grid = [5, 10, 20, 50, 100]
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    for d in ds:
        ys = np.asarray([dm[d]["fixed_er"][str(k)] for k in grid])
        ax.plot(grid, ys / max(abs(ys[0]), 1e-9), marker="o", ms=3, lw=1.1, label=PRETTY[d])
    ax.set_xscale("log")
    ax.set_xticks(grid)
    ax.set_xticklabels([str(k) for k in grid])
    ax.set_xlabel("retrieval depth $k$")
    ax.set_ylabel("ER@5 relative to $k{=}5$")
    ax.axhline(1.0, color="k", lw=0.6, ls=":")
    ax.legend(frameon=False, fontsize=6.5, ncol=2)
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "depth_saturation.pdf"), bbox_inches="tight")
    plt.close(fig)


def significance(dap: dict, results_dir: str, m: int = 3) -> dict:
    """Wilcoxon signed-rank tests on per-request ER, for the main comparisons."""
    from scipy import stats
    out = {}
    pairs = [("uniform", "concat", "dups=0"), ("uniform", "concat", "dups=3"),
             ("uniform_dedup", "uniform", "dups=3"), ("uniform_dedup", "concat", "dups=3")]
    for a, b, lv in pairs:
        rows, wins = [], 0
        for d in dap:
            x = np.asarray(dap[d]["levels"][lv]["%s-%d" % (a, m)]["per_query_er"])
            y = np.asarray(dap[d]["levels"][lv]["%s-%d" % (b, m)]["per_query_er"])
            if x.size == 0 or np.allclose(x, y):
                p = 1.0
            else:
                p = float(stats.wilcoxon(x, y).pvalue)
            rows.append({"dataset": d, "mean_a": float(x.mean()), "mean_b": float(y.mean()),
                         "diff": float((x - y).mean()), "p": p})
            wins += int((x > y).sum())
        out["%s_vs_%s_%s" % (a, b, lv)] = {
            "per_dataset": rows,
            "mean_diff": float(np.mean([r["diff"] for r in rows])),
            "max_p": float(max(r["p"] for r in rows)),
            "requests_improved": wins,
        }
    with open(os.path.join(results_dir, "significance.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for k, v in out.items():
        print("%-34s mean diff %+0.4f, max p=%.2g" % (k, v["mean_diff"], v["max_p"]))
    return out


def table_dedup(results_dir: str, path: str) -> None:
    fp = os.path.join(results_dir, "dedup_threshold.json")
    if not os.path.exists(fp):
        write(path, "% dedup threshold table not generated yet\n")
        return
    res = json.load(open(fp))
    taus = ["0.70", "0.80", "0.85", "0.90", "0.95", "no-dedup"]
    rows = []
    for m in (3, 5):
        for tau in taus:
            cells, reds = [], []
            for d in res:
                e = res[d].get("m=%d/%s" % (m, tau))
                cells.append("%.3f" % e["er"] if e else "--")
                reds.append(e["redundancy"] if e else 0.0)
            avg = np.mean([res[d]["m=%d/%s" % (m, tau)]["er"] for d in res
                           if "m=%d/%s" % (m, tau) in res[d]])
            rows.append("$m=%d$ & %s & %s & %.3f & %.3f \\\\" % (
                m, tau.replace("no-dedup", "none"), " & ".join(cells), avg, np.mean(reds)))
    ds = list(res)
    tex = (r"""\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}ll""" + "r" * (len(ds) + 2) + r"""@{}}
\toprule
 & & """ + " & ".join(PRETTY[d] for d in ds) + r""" & Avg. & Red. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Sensitivity to the near-duplicate threshold $\tau_d$ (two-aspect requests, $c=3$).
The last row disables deduplication entirely. ER improves over a wide plateau and degrades
only when the threshold is high enough to admit genuine duplicates.}
\label{tab:dedup}
\end{table}
""")
    write(path, tex)


def table_red(dap: dict, path: str, m: int = 5) -> None:
    rows = []
    for lv, lvl in (("dups=0", "curated ($c=0$)"), ("dups=3", "duplicated ($c=3$)")):
        for key, label in (("concat", "Concat.\\ top-$m$"), ("uniform", "DAP (uniform)"),
                           ("uniform_dedup", "DAP (dedup)")):
            red = np.mean([dap[d]["levels"][lv]["%s-%d" % (key, m)]["redundancy"] for d in dap])
            tok = np.mean([dap[d]["levels"][lv]["%s-%d" % (key, m)]["tokens"] for d in dap])
            rows.append("%s & %s & %.2f & %.0f \\\\" % (lvl, label, red, tok))
    tex = (r"""\begin{table}[t]
\centering
\small
\begin{tabular}{@{}llrr@{}}
\toprule
Memory bank & Method ($m=5$) & Redundancy & Tokens \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Within-pack redundancy (mean pairwise TF-IDF cosine) and pack size at $m=5$,
macro-averaged. Deduplication keeps the pack as short as the curated-memory baseline while
removing almost all repeated content, so breadth is bought with slots, not with tokens.}
\label{tab:red}
\end{table}
""")
    write(path, tex)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data")
    ap.add_argument("--tables", default="paper/tables")
    ap.add_argument("--figs", default="paper/fig")
    args = ap.parse_args()
    os.makedirs(args.tables, exist_ok=True)
    os.makedirs(args.figs, exist_ok=True)
    dap2 = load_dap(args.results, 2)
    dm_path = os.path.join(args.results, "depth_matched.json")
    dm = json.load(open(dm_path)) if os.path.exists(dm_path) else {}
    print("two-aspect:", list(dap2), "| depth:", list(dm))
    stats = dataset_stats(args.data)
    table_datasets(stats, dap2, os.path.join(args.tables, "tab_datasets.tex"))
    table_main(dap2, os.path.join(args.tables, "tab_main.tex"))
    table_acov(dap2, os.path.join(args.tables, "tab_acov.tex"))
    table_alloc(dap2, os.path.join(args.tables, "tab_alloc.tex"))
    table_perds(dap2, os.path.join(args.tables, "tab_perds.tex"))
    table_tfidf(args.results, os.path.join(args.tables, "tab_tfidf.tex"))
    table_dedup(args.results, os.path.join(args.tables, "tab_dedup.tex"))
    table_red(dap2, os.path.join(args.tables, "tab_red.tex"))
    if dap2:
        significance(dap2, args.results)
    if dm:
        table_depth(dm, os.path.join(args.tables, "tab_depth.tex"))
        table_knee(dm, os.path.join(args.tables, "tab_knee.tex"))
        figures(dap2, dm, args.figs)
    print("done")


if __name__ == "__main__":
    main()