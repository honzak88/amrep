"""Tables and a text summary of experiment 7 (Chapter 6), from results/exp7_*.csv.

Writes the bodies of the LaTeX tables to ../paper/generated/ and prints the summary that the
chapter quotes. Run from the repository root:  python3 experiments/exp7_report.py
"""
import collections
import csv
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import realdata  # noqa: E402

CODE = pathlib.Path(__file__).resolve().parent
RES, GEN = CODE / "results", CODE.parent / "paper" / "generated"
METHODS = ("AMRep", "RFF", "Nystrom uniform", "Nystrom k-means")


def read(stem):
    return list(csv.DictReader(open(RES / f"exp7_{stem}.csv")))


def sig2(x):
    """Two significant digits in plain decimals."""
    if x != x:
        return "--"
    if x == 0:
        return "0"
    if x < 1e-5:
        return "$<10^{-5}$"
    e = int(np.floor(np.log10(abs(x))))
    return f"{x:.{max(1 - e, 0)}f}"


def pct(x):
    """A share as a percentage with two significant digits."""
    x *= 100
    return f"{x:.0f}" if x >= 9.95 else f"{x:.1f}" if x >= 0.995 else f"{x:.2f}" if x >= 0.0995 else f"{x:.3f}"


def mean(v):
    v = [float(x) for x in v]
    return float(np.mean(v)) if v else float("nan")


def chosen(dec, cmp_rows, name):
    """Per split: the rows of the comparison at the length that the decision rule looks at."""
    out = {}
    for d in dec:
        if d["data"] != name:
            continue
        rows = [r for r in cmp_rows if r["data"] == name and r["split"] == d["split"]]
        if d["verdict"] == "AMRep":
            rows = [r for r in rows if r["tag"] == "quarter"]
        else:
            top = max(int(r["length"]) for r in rows if r["tag"] == "fps")
            rows = [r for r in rows if r["tag"] == "fps" and int(r["length"]) == top]
        out[int(d["split"])] = (d, {r["method"]: r for r in rows})
    return out


def main():
    dec, cmp_rows, cer, cost, drift = read("decision"), read("comparison"), read("certificate"), read("cost"), read("drift")
    GEN.mkdir(parents=True, exist_ok=True)
    names = [n for n in realdata.SETS if any(r["data"] == n for r in cmp_rows)]
    t1, t2, t3, tw, hits_all, both, even = [], [], [], [], [], [], []
    print("Per data set: verdict, length, errors (AMRep, RFF, Nystrom uniform, Nystrom k-means), same NN (AMRep, RFF), hits")
    for name in names:
        D = realdata.load(name)
        ch = chosen(dec, cmp_rows, name)
        ds = [ch[s][0] for s in sorted(ch)]
        mult = collections.Counter(d["mult"] for d in ds).most_common(1)[0]
        ver = collections.Counter(d["verdict"] for d in ds).most_common(1)[0]
        covers = [d["cover_quarter"] for d in ds]
        cov = f"$>${realdata_afford()}" if sum(c.startswith(">") for c in covers) * 2 > len(covers) else \
            f"{int(np.median([int(c) for c in covers if not c.startswith('>')]))}"
        exact = mean(next(iter(ch[s][1].values()))["bacc_exact"] for s in ch)
        t1.append(f"{name} & {D['what']} & {len(D['n'])} & {D['y'].max() + 1} & {D['P'].shape[1]} & {int(np.median(D['n']))} & "
                  f"{float(mult[0]):g}{'' if mult[1] == len(ds) else f' ({mult[1]}/{len(ds)})'} & {exact:.3f}\\\\")
        err = {m: mean(ch[s][1][m]["median_rel_error"] for s in ch if m in ch[s][1]) for m in METHODS}
        nn = {m: mean(ch[s][1][m]["same_nn"] for s in ch if m in ch[s][1]) for m in METHODS}
        acc = {m: mean(ch[s][1][m]["bacc"] for s in ch if m in ch[s][1]) for m in METHODS}
        hits = sum((float(ch[s][1]["AMRep"]["median_rel_error"]) < float(ch[s][1]["RFF"]["median_rel_error"]))
                   == (ch[s][0]["verdict"] == "AMRep") for s in ch)
        hits_all.append((name, hits, len(ch)))
        length = int(np.median([int(ch[s][1]["AMRep"]["length"]) for s in ch]))
        rho_s = {int(r["split"]): float(r["rho_query"]) for r in cer if r["data"] == name and int(r["split"]) in ch
                 and r["tag"] == ch[int(r["split"])][1]["AMRep"]["tag"] and r["length"] == ch[int(r["split"])][1]["AMRep"]["length"]}
        rho = float(np.mean(list(rho_s.values())))
        hits2 = sum((float(ch[s][1]["AMRep"]["median_rel_error"]) < float(ch[s][1]["RFF"]["median_rel_error"]))
                    == (ch[s][0]["verdict"] == "AMRep" and rho_s[s] <= 0.15) for s in ch)
        hits_nn = sum((float(ch[s][1]["AMRep"]["same_nn"]) > float(ch[s][1]["RFF"]["same_nn"]))
                      == (ch[s][0]["verdict"] == "AMRep") for s in ch)
        both.append((name, hits2, hits_nn, len(ch)))
        worst = {m: mean(ch[s][1][m]["worst5_rel_error"] for s in ch if m in ch[s][1]) for m in METHODS}
        tw.append(f"{name} & {length} & " + " & ".join(f"{sig2(err[m])} & {sig2(worst[m])}" for m in ("AMRep", "Nystrom uniform", "Nystrom k-means")) + "\\\\")
        vtxt = ver[0] if ver[1] == len(ds) else f"{ver[0]} ({ver[1]}/{len(ds)})"
        t2.append(f"{name} & {cov} & {vtxt} & {length} & {rho:.2f} & " + " & ".join(sig2(err[m]) for m in ("AMRep", "RFF"))
                  + f" & {nn['AMRep']:.2f} & {nn['RFF']:.2f} & {acc['AMRep']:.2f} & {acc['RFF']:.2f} & {hits}/{len(ch)}\\\\")
        print(f"  {name:<15} cover {cov:<8} {vtxt:<12} m={length:<5} err " + " ".join(f"{err[m]:.4f}" for m in METHODS)
              + f" | nn {nn['AMRep']:.3f} {nn['RFF']:.3f} | bacc exact {exact:.3f} AMRep {acc['AMRep']:.3f} RFF {acc['RFF']:.3f} | hits {hits}/{len(ch)}"
              + f" | rho {rho:.3f} hits with certificate {hits2}/{len(ch)}, by same NN {hits_nn}/{len(ch)} | worst5 "
              + " ".join(f"{worst[m]:.4f}" for m in METHODS))
        sp = {m: [ch[s][1][m] for s in ch if m in ch[s][1]] for m in ("AMRep threshold", "AMRep local")}
        c = [r for r in cost if r["data"] == name]
        if sp["AMRep threshold"]:
            kept = float(np.mean([float(r["stored"]) / int(r["length"]) for r in sp["AMRep threshold"]]))
            even.append(1e3 * float(c[0]["ms_embed_amrep"]) / float(c[0]["us_exact_pair"]))
            t3.append(f"{name} & {length} & {sig2(err['AMRep'])} & {100 * kept:.{1 if kept < 0.1 else 0}f}\\,\\% & "
                      f"{sig2(mean(r['median_rel_error'] for r in sp['AMRep threshold']))} & "
                      f"{mean(r['stored'] for r in sp['AMRep local']):.0f} & {sig2(mean(r['median_rel_error'] for r in sp['AMRep local']))}"
                      + (f" & {sig2(float(c[0]['ms_embed_amrep']))} & {sig2(float(c[0]['ms_embed_rff']))} & "
                         f"{sig2(float(c[0]['us_compare']))} & {float(c[0]['us_exact_pair']):.0f}" if c else " & & & &") + "\\\\")
    (GEN / "tab_realdata.tex").write_text("\n".join(t1) + "\n\\bottomrule\n")
    (GEN / "tab_rule.tex").write_text("\n".join(t2) + "\n\\bottomrule\n")
    (GEN / "tab_sparse.tex").write_text("\n".join(t3) + "\n\\bottomrule\n")
    (GEN / "tab_worst.tex").write_text("\n".join(tw) + "\n\\bottomrule\n")
    print("rule with the certificate (AMRep only if rho <= 0.15): hits", sum(b[1] for b in both), "of", sum(b[3] for b in both),
          "; size rule judged by the same-neighbour share: hits", sum(b[2] for b in both), "of", sum(b[3] for b in both))
    print(f"one embedding costs as much as {min(even):.1f} to {max(even):.0f} exact comparisons (median {np.median(even):.0f})")
    print("rule: hits", sum(h for _, h, _ in hits_all), "of", sum(n for _, _, n in hits_all), "splits;",
          "sets with all splits hit:", sum(h == n for _, h, n in hits_all), "of", len(hits_all))

    print("\nMedian relative error by vector length (mean over splits); columns:", sorted({int(r['length']) for r in cmp_rows if r['tag'] == 'fps'}))
    for name in names:
        for m in METHODS:
            by = collections.defaultdict(list)
            for r in cmp_rows:
                if r["data"] == name and r["method"] == m and r["tag"] == "fps":
                    by[int(r["length"])].append(float(r["median_rel_error"]))
            print(f"  {name:<15} {m:<16} " + " ".join(f"{np.mean(by[k]):9.4f}" for k in sorted(by)))

    rho = np.array([float(r["rho_query"]) for r in cer])
    e = np.array([float(r["median_rel_error"]) for r in cer])
    low = rho <= 0.15
    print(f"\ncertificate: {len(cer)} cells (data set, split, landmark set); rho <= 0.15 in {low.sum()}, of which error <= 5% in "
          f"{(e[low] <= 0.05).sum()}; rho > 0.15 in {(~low).sum()}, of which error <= 5% in {(e[~low] <= 0.05).sum()}")
    print(f"  largest error with rho <= 0.15: {e[low].max() if low.any() else float('nan'):.4f}; pairs checked "
          f"{sum(int(r['pairs']) for r in cer)}, below zero {sum(int(r['below_zero']) for r in cer)}, above the bound "
          f"{sum(int(r['above_bound']) for r in cer)}; median of the cells' median gap/bound "
          f"{np.median([float(r['median_gap_over_bound']) for r in cer]):.4f}")

    t4 = []
    print("\ndrift (means over splits):")
    for name in names:
        r = [x for x in drift if x["data"] == name]
        if not r:
            continue
        v = [mean(x[k] for x in r) for k in ("rho_kept", "rho_left_out", "rho_left_out_full_pool", "err_amrep_partial_pool",
                                             "err_amrep_full_pool", "err_rff")]
        t4.append(f"{name} & {r[0]['classes_left_out']} of {realdata.load(name)['y'].max() + 1} & {r[0]['length']} & " + " & ".join("$<0.001$" if x < 0.001 else f"{x:.2f}" for x in v[:3]) + " & "
                  + " & ".join(sig2(x) for x in v[3:]) + "\\\\")
        print(f"  {name:<15} " + " ".join(f"{x:.4f}" for x in v))
    (GEN / "tab_drift.tex").write_text("\n".join(t4) + "\n\\bottomrule\n")
    if (RES / "exp7_landmarks.csv").exists():
        acceptance(cmp_rows, cer, names)
    if (RES / "exp7_extent.csv").exists():
        print("\nextent of the data (first split): kernel width in sd, largest |coordinate|, observations beyond 3 sd, "
              "landmarks of a farthest-point cover beyond 3 sd")
        for r in read("extent"):
            print(f"  {r['data']:<15} {float(r['kernel_width_sd']):8.3f} {float(r['largest_coordinate']):6.1f} "
                  f"{float(r['obs_beyond_3sd']):7.4f} {float(r['landmarks_beyond_3sd']):6.3f}  (m = {r['length']}, "
                  f"gamma eps^2 = {float(r['g_eps2']):.2f})")


ZONES = ((-1.0, 0.15), (0.15, 0.3), (0.3, 9.0))


def acceptance(cmp_rows, cer, names):
    """The certificate as a criterion, for cover, k-means and uniform landmarks: summary and Table 6.4."""
    lmk = read("landmarks")
    C = {(r["data"], r["split"], r["tag"], r["length"], r["method"]): r for r in cmp_rows}
    key = lambda c: (c["data"], c["split"], c["tag"], c["length"])
    cells = {"cover": [(c, C[key(c) + ("AMRep",)]) for c in cer],
             "k-means": [(c, C[key(c) + ("Nystrom k-means",)]) for c in lmk if c["landmarks"] == "k-means"],
             "uniform": [(c, C[key(c) + ("Nystrom uniform",)]) for c in lmk if c["landmarks"] == "uniform"]}
    print("\ncertificate as a criterion, by choice of landmarks (cells: data set, split, landmark set)")
    for lab, v in cells.items():
        rho = np.array([float(c["rho_query"]) for c, _ in v])
        e = np.array([float(c["median_rel_error"]) for c, _ in v])
        rff = np.array([float(C[key(c) + ("RFF",)]["median_rel_error"]) for c, _ in v])
        nn = np.array([float(a["same_nn"]) for _, a in v])
        nnr = np.array([float(C[key(c) + ("RFF",)]["same_nn"]) for c, _ in v])
        print(f"  {lab}: {len(v)} cells, {sum(int(c['pairs']) for c, _ in v)} pairs, below zero "
              f"{sum(int(c['below_zero']) for c, _ in v)}, above the bound {sum(int(c['above_bound']) for c, _ in v)}")
        for lo, hi in ZONES:
            z = (rho > lo) & (rho <= hi)
            if not z.any():
                continue
            print(f"    rho in ({max(lo, 0):g}, {hi if hi < 1 else 1:g}]: {z.sum()} cells; error <= 5% in {(e[z] <= 0.05).sum()}, "
                  f"largest {e[z].max():.4f}, median {np.median(e[z]):.4f}; closer to MMD than RFF in {(e[z] < rff[z]).sum()}, "
                  f"median factor {np.median(rff[z] / np.maximum(e[z], 1e-12)):.3g}; same NN at least as often as RFF in "
                  f"{(nn[z] >= nnr[z]).sum()}, smallest same-NN share {nn[z].min():.3f}")
    zrows = []
    labels = ("$\\rho\\le0.15$", "$0.15<\\rho\\le0.3$", "$\\rho>0.3$")
    for (lo, hi), zl in zip(ZONES, labels):
        for i, (lab, v) in enumerate(cells.items()):
            w = [(c, a) for c, a in v if lo < float(c["rho_query"]) <= hi]
            e = np.array([float(c["median_rel_error"]) for c, _ in w])
            rff = np.array([float(C[key(c) + ("RFF",)]["median_rel_error"]) for c, _ in w])
            nn = np.array([float(a["same_nn"]) for _, a in w])
            nnr = np.array([float(C[key(c) + ("RFF",)]["same_nn"]) for c, _ in w])
            zrows.append(f"{zl if i == 0 else ''} & {lab} & {len(w)} & {(e <= 0.05).sum()} & {pct(float(np.median(e)))} & "
                         f"{pct(float(e.max()))} & {(e < rff).sum()} & {(nn >= nnr).sum()}\\\\"
                         + ("\n\\addlinespace" if i == 2 and zl != labels[-1] else ""))
    (GEN / "tab_zones.tex").write_text("\n".join(zrows) + "\n\\bottomrule\n")
    rows = []
    for name in names:
        d = realdata.load(name)["P"].shape[1]
        line = [name, str(d)]
        for lab in ("cover", "k-means"):
            for L in ("64", "256", "1024", "4096"):
                r = [float(c["rho_query"]) for c, _ in cells[lab] if c["data"] == name and c["tag"] == "fps" and c["length"] == L]
                if not r:
                    line.append("--")
                    continue
                x = float(np.mean(r))
                s = "$<$0.01" if x < 0.005 else f"{x:.2f}"
                line.append(f"\\textbf{{{s}}}" if x <= 0.15 else s)
        rows.append(" & ".join(line) + "\\\\")
    (GEN / "tab_accept.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")


def realdata_afford():
    return 4096


if __name__ == "__main__":
    main()
