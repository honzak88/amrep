"""Figures of Chapter 6 from results/exp7_*.csv, written to ../paper/figures/ as PDF.

Run from the repository root:  python3 experiments/exp7_figures.py      (needs matplotlib)
"""
import collections
import csv
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import realdata  # noqa: E402

CODE = pathlib.Path(__file__).resolve().parent
RES, FIG = CODE / "results", CODE.parent / "paper" / "figures"
# one colour per method in every figure; AMRep is the series the chapter is about
STYLE = {"AMRep": dict(color="#0072B2", marker="o", lw=1.8, ls="-", ms=4.5, zorder=4),
         "RFF": dict(color="#D9963A", marker="s", lw=1.0, ls="-", ms=3.5, zorder=3),
         "Nystrom uniform": dict(color="#8C8C8C", marker="^", lw=1.0, ls=":", ms=3.5, zorder=2),
         "Nystrom k-means": dict(color="#5FA898", marker="D", lw=1.0, ls="--", ms=3.0, zorder=2)}
# names in the result files: "AMRep" is the embedding with cover landmarks, "Nystrom ..." the same embedding
# with landmarks drawn uniformly from the database observations or placed by k-means
NAMES = {"AMRep": "AMRep, cover landmarks", "RFF": "random Fourier features",
         "Nystrom uniform": "AMRep, uniform landmarks", "Nystrom k-means": "AMRep, k-means landmarks"}
ALARM, GREY = "#C0392B", "#555555"


def read(stem):
    return list(csv.DictReader(open(RES / f"exp7_{stem}.csv")))


def style():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "axes.titleweight": "regular", "legend.frameon": False,
                         "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 400,
                         "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def fig_lengths():
    """Error against vector length, one panel per data set."""
    rows = read("comparison")
    names = [n for n in realdata.SETS if any(r["data"] == n for r in rows)]
    fig, axes = plt.subplots(4, 4, figsize=(7.2, 7.4), sharex=True)
    flat = axes.ravel()
    for ax, name in zip(flat, names):
        d = realdata.load(name)["P"].shape[1]
        for m, st in STYLE.items():
            by = collections.defaultdict(dict)
            for r in rows:
                if r["data"] == name and r["method"] == m and r["tag"] == "fps":
                    by[int(r["split"])][int(r["length"])] = max(float(r["median_rel_error"]), 1e-6)
            xs = sorted({k for s in by.values() for k in s})
            for s in by.values():
                ax.plot(xs, [s.get(k, np.nan) for k in xs], color=st["color"], lw=0.5, alpha=0.3, zorder=1)
            ax.plot(xs, [np.mean([s[k] for s in by.values() if k in s]) for k in xs], **st)
        q = [r for r in rows if r["data"] == name and r["method"] == "AMRep" and r["tag"] == "quarter"]
        if q:
            ax.plot(np.median([int(r["length"]) for r in q]), max(np.mean([float(r["median_rel_error"]) for r in q]), 1e-6),
                    marker="o", ms=7, mfc="none", mec=STYLE["AMRep"]["color"], mew=1.3, ls="none", zorder=5)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([64, 256, 1024, 4096], ["64", "256", "1k", "4k"])
        ax.minorticks_off()
        ax.margins(0.08)
        ax.set_title(f"{name}, d = {d}")
    for ax in flat[len(names):]:
        ax.axis("off")
    for ax in flat[len(names) - 4:len(names)]:
        ax.tick_params(labelbottom=True)
    handles = [plt.Line2D([], [], label=NAMES[m], **{k: v for k, v in st.items() if k != "zorder"}) for m, st in STYLE.items()]
    handles.append(plt.Line2D([], [], marker="o", ms=7, mfc="none", mec=STYLE["AMRep"]["color"], mew=1.3, ls="none",
                              label="AMRep, greedy cover at γε² = 1/4"))
    handles.append(plt.Line2D([], [], color=GREY, lw=0.5, alpha=0.5, label="single splits"))
    flat[-1].legend(handles=handles, loc="center right", bbox_to_anchor=(1.05, 0.5), handlelength=2.6)
    fig.supxlabel("vector length (numbers stored per sample)", fontsize=9)
    fig.supylabel("median relative error of the squared distance", fontsize=9)
    fig.subplots_adjust(hspace=0.42, wspace=0.42)
    return fig


def fig_certificate():
    """Certificate rho against the observed error for three choices of landmarks.

    One point per data set, split and landmark set; accepted cases with an error above 5 % are drawn in red.
    """
    lmk = read("landmarks")
    sets = [("cover landmarks", read("certificate"), "AMRep")]
    sets += [(f"{lab} landmarks", [r for r in lmk if r["landmarks"] == lab], "Nystrom " + lab) for lab in ("k-means", "uniform")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), sharex=True, sharey=True)
    for ax, (title, cer, key) in zip(axes, sets):
        rho = np.maximum([float(r["rho_query"]) for r in cer], 1e-4)
        err = np.maximum([float(r["median_rel_error"]) for r in cer], 1e-6)
        low = rho <= 0.15
        bad = low & (err > 0.05)
        ax.axvline(0.15, color=GREY, lw=0.6, ls="--", zorder=1)
        ax.axhline(0.05, color=GREY, lw=0.6, ls="--", zorder=1)
        ax.scatter(rho[~bad], err[~bad], s=9, color=STYLE[key]["color"], alpha=0.5, lw=0, zorder=3)
        ax.scatter(rho[bad], err[bad], s=16, color=ALARM, lw=0, zorder=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.margins(0.06)
        ax.set_title(f"{title.split()[0]}: {int((err[low] <= 0.05).sum())} of {int(low.sum())}")
    ax = axes[0]
    ax.annotate("ρ = 0.15", (0.15, ax.get_ylim()[0]), xytext=(-3, 4), textcoords="offset points", fontsize=8, color=GREY,
                ha="right", va="bottom", rotation=90)
    ax.annotate("5 %", (ax.get_xlim()[0], 0.05), xytext=(3, 3), textcoords="offset points", fontsize=8, color=GREY)
    ax.set_ylabel("median relative error\nof the squared distance")
    fig.supxlabel("certificate ρ (mean over query samples)", fontsize=9)
    fig.suptitle("Accepted cases (ρ ≤ 0.15) with an error of at most 5 %, by kind of landmarks", x=0.125, y=0.99, ha="left", fontsize=9)
    fig.subplots_adjust(wspace=0.12, bottom=0.2, top=0.82)
    return fig


def fig_covers():
    """Growth of the greedy cover as the radius shrinks."""
    cov, dec = read("covers"), read("decision")
    fig, ax = plt.subplots(figsize=(3.5, 3.9))
    ends = []
    for name in realdata.SETS:
        r = sorted((x for x in cov if x["data"] == name), key=lambda x: -float(x["g_eps2"]))
        if not r:
            continue
        v = collections.Counter(d["verdict"] for d in dec if d["data"] == name).most_common(1)[0][0]
        x = [float(t["g_eps2"]) for t in r]
        y = [int(t["cover_size"]) / int(t["pool"]) for t in r]
        ax.plot(x, y, color=STYLE[v]["color"], lw=1.0, marker="o", ms=2.2, alpha=0.9)
        ends.append([y[-1], name, STYLE[v]["color"]])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xticks([4, 1, 0.25, 0.0625], ["4", "1", "1/4", "1/16"])
    ax.minorticks_off()
    ax.axvline(0.25, color=GREY, lw=0.6, ls="--", zorder=1)
    ends.sort()
    pos, last = [], -np.inf
    for y, _, _ in ends:                                    # spread the labels at the right end
        last = max(np.log10(y), last + 0.19)
        pos.append(last)
    shift = max(pos[-1] - 0.0, 0)
    for (y, name, col), p in zip(ends, pos):
        ax.annotate(name, (0.0625, y), xytext=(1.04, 10 ** (p - shift)), textcoords=("axes fraction", "data"), fontsize=7,
                    color=col, va="center", arrowprops=dict(arrowstyle="-", color=col, lw=0.4, shrinkA=0, shrinkB=1))
    ax.legend(handles=[plt.Line2D([], [], color=STYLE[v]["color"], lw=1.0, marker="o", ms=2.2, label=f"size rule: {lab}")
                       for v, lab in (("AMRep", "AMRep"), ("RFF", "random features"))], loc="lower left", bbox_to_anchor=(0.0, 1.0),
              ncol=2, fontsize=8, borderaxespad=0.2)
    ax.set_xlabel("γε² (finer cover →)")
    ax.set_ylabel("landmarks per observation covered")
    return fig


if __name__ == "__main__":
    style()
    FIG.mkdir(parents=True, exist_ok=True)
    for stem, f in (("lengths", fig_lengths), ("certificate", fig_certificate), ("covers", fig_covers)):
        fig = f()
        fig.savefig(FIG / f"exp7_{stem}.pdf")
        plt.close(fig)
        print("wrote", FIG / f"exp7_{stem}.pdf")
