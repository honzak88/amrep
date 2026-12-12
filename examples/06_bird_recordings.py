"""A real case: finding the most similar recording in a collection of bird-song recordings.

The data are 548 ten-second field recordings. Each recording is a set of 2 to 43 sound
segments, and each segment is described by 38 acoustic features; the label says whether
a Brown Creeper is heard (Briggs et al., J. Acoust. Soc. Am. 131(6), 2012; the file
ships with the Python package `mil`). A recording is a sample in the sense of this
package, and MMD is a distance between two recordings.

The script splits the recordings twenty times at random into a database (two thirds)
and queries (one third). Everything is fitted on the database only. For every query it
finds the nearest database recording and predicts its label, using

    exact MMD                 every segment of the query against every segment of the database
    AMRep                     vectors of 16 to 1,024 numbers (k-means landmarks, the default)
    random Fourier features   vectors of the same lengths
    mean of the segments      one vector of 38 numbers per recording, no kernel

and reports how far the vector distances are from MMD, how often the nearest recording is
the one exact MMD finds, how well the label is predicted, and the time taken.

Run from the repository root (needs the data: `python experiments/get_data.py`, once):

    python examples/06_bird_recordings.py                 # about three minutes; writes the CSV and the figure
    python examples/06_bird_recordings.py --figure-only   # redraws the figure from the stored CSV
"""
import csv
import pathlib
import sys
import time

import numpy as np

import amrep

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent / "experiments" / "data" / "birds_brown_creeper.csv"
STEM = HERE / "06_bird_recordings"
LENGTHS = (16, 32, 64, 128, 256, 512, 1024)
SPLITS = 20
FIELDS = ("split", "method", "length", "median_rel_error", "same_nn", "balanced_accuracy", "mean_rho",
          "fit_s", "embed_s", "search_s")


def load():
    """Recordings as a list of (segments x 38) arrays, and their labels."""
    if not DATA.exists():
        sys.exit(f"{DATA} not found. Fetch the data once with:  python experiments/get_data.py")
    bags, labels, order = {}, {}, []
    with open(DATA, encoding="utf-8", errors="replace") as f:
        for row in csv.reader(f):
            if not row:
                continue
            if row[1] not in bags:
                bags[row[1]], labels[row[1]] = [], row[0]
                order.append(row[1])
            bags[row[1]].append([float(v) for v in row[2:]])
    names = sorted(set(labels.values()))
    return [np.array(bags[b]) for b in order], np.array([names.index(labels[b]) for b in order])


def balanced_accuracy(truth, predicted):
    return float(np.mean([np.mean(predicted[truth == c] == c) for c in np.unique(truth)]))


def split(labels, rng):
    """Two thirds of every class into the database, the rest into the queries."""
    db = np.zeros(len(labels), bool)
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        db[idx[:round(2 * len(idx) / 3)]] = True
    return np.flatnonzero(db), np.flatnonzero(~db)


def measure():
    bags, y = load()
    print(f"{len(bags)} recordings, {sum(map(len, bags))} segments, {bags[0].shape[1]} features, "
          f"{int(y.sum())} recordings of class 1")
    rows = []
    for s in range(SPLITS):
        rng = np.random.default_rng(s)
        i_db, i_q = split(y, rng)
        train = np.concatenate([bags[i] for i in i_db])
        mu, sd = train.mean(0), train.std(0)
        sd[sd == 0] = 1.0
        db = [(bags[i] - mu) / sd for i in i_db]             # features scaled with the database only
        qs = [(bags[i] - mu) / sd for i in i_q]
        train = (train - mu) / sd
        gamma = amrep.median_gamma(train)                    # the default kernel width of the package

        def score(d2, exact=None, nn_exact=None):
            nn = d2.argmin(1)
            err = float(np.median(np.abs(d2 - exact) / exact)) if exact is not None else float("nan")
            same = float(np.mean(nn == nn_exact)) if nn_exact is not None else float("nan")
            return err, same, balanced_accuracy(y[i_q], y[i_db][nn])

        t = time.perf_counter()
        exact = amrep.pairwise_mmd2(qs, db, gamma=gamma)     # queries x database, squared MMD
        nn_exact = exact.argmin(1)
        t_exact = time.perf_counter() - t
        rows.append(dict(split=s, method="exact MMD", length=0, same_nn=1.0,
                         balanced_accuracy=score(exact)[2], search_s=t_exact))

        means_db, means_q = np.array([b.mean(0) for b in db]), np.array([b.mean(0) for b in qs])
        _, same, acc = score(amrep.sq_dists(means_q, means_db), None, nn_exact)
        rows.append(dict(split=s, method="mean of segments", length=train.shape[1], same_nn=same, balanced_accuracy=acc))

        for length in LENGTHS:
            t = time.perf_counter()
            model = amrep.AMRep(length, gamma=gamma, random_state=s).fit(train)
            t_fit = time.perf_counter() - t
            t = time.perf_counter()
            v_db = model.transform(db)
            q = model.embed(qs)                              # vectors and certificates of the queries
            t_embed = time.perf_counter() - t
            t = time.perf_counter()
            d2 = amrep.sq_dists(q.vectors, v_db)
            d2.argmin(1)
            t_search = time.perf_counter() - t
            err, same, acc = score(d2, exact, nn_exact)
            rows.append(dict(split=s, method="AMRep", length=model.n_landmarks_, median_rel_error=err, same_nn=same,
                             balanced_accuracy=acc, mean_rho=float(q.rho.mean()), fit_s=t_fit, embed_s=t_embed,
                             search_s=t_search))

            rff = amrep.RandomFourierFeatures(length, gamma=gamma, random_state=s).fit(train)
            err, same, acc = score(amrep.sq_dists(rff.transform(qs), rff.transform(db)), exact, nn_exact)
            rows.append(dict(split=s, method="random Fourier features", length=length, median_rel_error=err,
                             same_nn=same, balanced_accuracy=acc))
        print(f"split {s + 1:2d} of {SPLITS}: {len(i_db)} database and {len(i_q)} query recordings, "
              f"gamma {gamma:.4f}, exact MMD {t_exact:.2f} s")
    with open(f"{STEM}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    return rows


def read():
    with open(f"{STEM}.csv") as f:
        return [{k: (v if k == "method" else float(v) if v else float("nan")) for k, v in r.items()}
                for r in csv.DictReader(f)]


def mean(rows, method, key, length=None):
    v = [float(r.get(key, float("nan"))) for r in rows
         if r["method"] == method and (length is None or int(r["length"]) == length)]
    return float(np.nanmean(v))


def report(rows):
    print(f"\nMeans over {SPLITS} random splits. Error: median relative error of the squared distance against")
    print("squared MMD. Same nearest: share of queries whose nearest database recording is the one exact MMD finds.\n")
    print(f"{'vector':>7}  {'------------ AMRep ------------':^34}  {'--- random Fourier features ---':^31}")
    print(f"{'length':>7}  {'error':>7} {'same nearest':>13} {'accuracy':>9} {'rho':>6}  {'error':>7} {'same nearest':>13} {'accuracy':>9}")
    for length in LENGTHS:
        a = [mean(rows, "AMRep", k, length) for k in ("median_rel_error", "same_nn", "balanced_accuracy", "mean_rho")]
        r = [mean(rows, "random Fourier features", k, length) for k in ("median_rel_error", "same_nn", "balanced_accuracy")]
        print(f"{length:7d}  {a[0]:7.1%} {a[1]:13.1%} {a[2]:9.3f} {a[3]:6.3f}  {r[0]:7.1%} {r[1]:13.1%} {r[2]:9.3f}")
    print(f"\nexact MMD: balanced accuracy {mean(rows, 'exact MMD', 'balanced_accuracy'):.3f}, "
          f"{mean(rows, 'exact MMD', 'search_s'):.2f} s per split for all queries against the database")
    print(f"mean of the segments (38 numbers): same nearest {mean(rows, 'mean of segments', 'same_nn'):.1%}, "
          f"balanced accuracy {mean(rows, 'mean of segments', 'balanced_accuracy'):.3f}")
    for length in (256, 1024):
        f, e, s = (mean(rows, "AMRep", k, length) for k in ("fit_s", "embed_s", "search_s"))
        print(f"AMRep with {length} landmarks: {f:.2f} s to build the landmarks, {e:.2f} s to embed all recordings, "
              f"{s * 1000:.1f} ms to search")
    ok = [length for length in LENGTHS if mean(rows, "AMRep", "mean_rho", length) <= amrep.ACCEPT]
    if ok:
        print(f"the mean certificate of the queries is at most {amrep.ACCEPT} from {ok[0]} landmarks on")

    def per_split(method, key, length=None):
        return np.array([float(r[key]) for r in sorted(rows, key=lambda r: int(r["split"]))
                         if r["method"] == method and (length is None or int(r["length"]) == length)])

    print("\nsplits (of 20) in which AMRep was ahead of random Fourier features of the same length:")
    for length in LENGTHS:
        nn = per_split("AMRep", "same_nn", length) - per_split("random Fourier features", "same_nn", length)
        acc = per_split("AMRep", "balanced_accuracy", length) - per_split("random Fourier features", "balanced_accuracy", length)
        print(f"{length:7d}  same nearest: {int((nn > 0).sum()):2d}   accuracy: higher in {int((acc > 0).sum()):2d}, "
              f"equal in {int((acc == 0).sum()):2d}, mean difference {acc.mean():+.3f}")
    ex = per_split("exact MMD", "balanced_accuracy")
    print(f"balanced accuracy of exact MMD over the splits: mean {ex.mean():.3f}, standard deviation {ex.std(ddof=1):.3f}")
    for length in (16, 64, 1024):
        d = per_split("AMRep", "balanced_accuracy", length) - ex
        print(f"AMRep with {length} numbers minus exact MMD: mean {d.mean():+.3f}, standard deviation {d.std(ddof=1):.3f}")
    d = ex - per_split("mean of segments", "balanced_accuracy")
    print(f"exact MMD minus the mean of the segments: mean {d.mean():+.3f}, standard deviation {d.std(ddof=1):.3f}, "
          f"higher in {int((d > 0).sum())} splits")


def draw(rows):
    """The figure of the README: three panels against the length of the vector. Returns the figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    look = {"AMRep": dict(color="#1F5FA8", marker="o", ls="-", lw=1.9, ms=4.5, zorder=4),
            "random Fourier features": dict(color="#7A7A7A", marker="s", ls="--", lw=1.3, ms=3.8, zorder=3)}
    flat = {"exact MMD": dict(color="#111111", ls="-", lw=1.1, zorder=2),
            "mean of segments": dict(color="#555555", ls=":", lw=1.4, zorder=2)}
    style = {"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
             "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
             "axes.spines.right": False, "axes.titlelocation": "left", "axes.linewidth": 0.8,
             "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False}
    splits = sorted({int(r["split"]) for r in rows})

    def curve(method, key, s=None):
        return [np.nanmean([float(r[key]) for r in rows if r["method"] == method and int(r["length"]) == length
                            and (s is None or int(r["split"]) == s)]) for length in LENGTHS]

    def level(method, key):
        return float(np.mean([float(r[key]) for r in rows if r["method"] == method]))

    percent = FuncFormatter(lambda v, _: f"{100 * v:g} %")
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5), layout="constrained")
        panels = (("median_rel_error", "The error against MMD\nshrinks with the length", "Median error of squared distance"),
                  ("same_nn", "AMRep finds MMD's nearest\nrecording more often", "Same nearest as exact MMD"),
                  ("balanced_accuracy", "AMRep matches exact MMD's\naccuracy from 16 numbers", "Balanced accuracy"))
        for ax, (key, title, ylabel) in zip(axes, panels):
            for method, kw in look.items():
                for s in splits:                                  # the twenty splits, one thin line each
                    ax.plot(LENGTHS, curve(method, key, s), color=kw["color"], lw=0.5, alpha=0.16, zorder=1)
                ax.plot(LENGTHS, curve(method, key), **kw)        # their mean
            ax.set_xscale("log", base=2)
            ax.xaxis.set_major_locator(FixedLocator(LENGTHS[::2]))
            ax.xaxis.set_minor_locator(FixedLocator(LENGTHS[1::2]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.margins(x=0.06, y=0.06)
        axes[0].set_yscale("log")
        axes[0].yaxis.set_major_locator(FixedLocator([0.01, 0.03, 0.1, 0.3]))
        axes[0].yaxis.set_minor_locator(NullLocator())
        axes[0].yaxis.set_major_formatter(percent)
        axes[1].axhline(level("mean of segments", "same_nn"), **flat["mean of segments"])
        axes[1].set_ylim(0, 1.03)
        axes[1].yaxis.set_major_formatter(percent)
        for method in flat:
            axes[2].axhline(level(method, "balanced_accuracy"), **flat[method])
        axes[2].yaxis.set_major_locator(FixedLocator([0.80, 0.85, 0.90, 0.95]))
        axes[2].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
        rho = curve("AMRep", "mean_rho")[-1]                   # the certificate, known without exact MMD
        verdict = amrep.interpret_certificate(rho).split(" (")[0]
        axes[0].annotate(f"mean certificate {rho:.3f}:\n{verdict}", xy=(LENGTHS[-1], curve("AMRep", "median_rel_error")[-1]),
                         xytext=(LENGTHS[0] * 0.9, 0.0125), fontsize=8, color="#1F5FA8", va="bottom", ha="left",
                         arrowprops=dict(arrowstyle="-", color="#1F5FA8", lw=0.6, shrinkA=2, shrinkB=4))
        fig.supxlabel("Numbers per recording (length of the vector)", fontsize=9)
        names = {"AMRep": "AMRep", "random Fourier features": "random Fourier features", "exact MMD": "exact MMD",
                 "mean of segments": "mean of the segments (38 numbers)"}
        handles = [Line2D([], [], **{k: v for k, v in kw.items() if k != "zorder"}) for kw in (*look.values(), *flat.values())]
        fig.legend(handles, [names[m] for m in (*look, *flat)], loc="lower center", bbox_to_anchor=(0.5, 1.0),
                   ncol=4, handlelength=2.6, columnspacing=1.6)
    return fig


if __name__ == "__main__":
    rows = read() if "--figure-only" in sys.argv else measure()
    report(rows)
    try:
        fig = draw(rows)
    except ImportError:
        sys.exit("matplotlib is not installed, so the figure was not drawn")
    # Methods:
    # 1. 548 bird-song recordings, each a set of 2 to 43 sound segments with 38 features, were split 20 times at
    #    random into a database (two thirds of each class) and queries (one third).
    # 2. Features were standardised and the kernel width set by the median heuristic, both from the database only.
    # 3. Every recording was embedded with AMRep (k-means landmarks from the database) and with random Fourier
    #    features, at 16 to 1,024 numbers per recording; exact MMD was computed for every query-database pair.
    # 4. Per split: the median over all pairs of |squared distance - squared MMD| / squared MMD, the share of
    #    queries whose nearest database recording is the one exact MMD finds, and the balanced accuracy of the
    #    label of the nearest recording.
    # 5. Thin lines are the 20 splits, lines with markers their mean; horizontal lines are means over the splits
    #    for exact MMD and for the plain mean of the segments (Euclidean distance, no kernel).
    fig.savefig(f"{STEM}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    print(f"\nfigure written to {STEM}.png")
