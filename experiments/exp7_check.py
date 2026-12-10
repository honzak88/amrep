"""Recompute the numbers that Chapters 6 and 7 quote in their text from results/exp7_*.csv and exp5_budget.csv.

Independent of exp7_report.py: reads the result files directly. Prints every statement
with the value found and exits with status 1 if one of them does not hold.

Usage:  python3 experiments/exp7_check.py
"""
import collections
import csv
import os
import sys

import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def read(name):
    with open(os.path.join(R, f"exp7_{name}.csv")) as f:
        return list(csv.DictReader(f))


DEC, CMP, CER, COST, DRIFT, LMK, EXT = (read(n) for n in ("decision", "comparison", "certificate", "cost", "drift",
                                                           "landmarks", "extent"))
NAMES = list(dict.fromkeys(r["data"] for r in CMP))
VERDICT = {(d["data"], d["split"]): d["verdict"] for d in DEC}
FAILED = []


def say(text, ok):
    print(("ok    " if ok else "FAIL  ") + text)
    if not ok:
        FAILED.append(text)


def at_rule(r):
    """Rows at the landmark set the rule looks at: the cover at 1/4, or 4,096 landmarks."""
    if VERDICT[(r["data"], r["split"])] == "AMRep":
        return r["tag"] == "quarter"
    return r["tag"] == "fps" and r["length"] == "4096"


def table(column, rows=None):
    """{(data set, method): mean over splits} at the rule's landmark set."""
    acc = collections.defaultdict(list)
    for r in (rows if rows is not None else CMP):
        if at_rule(r):
            acc[(r["data"], r["method"])].append(float(r[column]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def by_split(column):
    return {(r["data"], r["split"], r["method"]): float(r[column]) for r in CMP if at_rule(r)}


ERR, NN, ACC, EXACT, W5 = (table(c) for c in ("median_rel_error", "same_nn", "bacc", "bacc_exact", "worst5_rel_error"))
RHO = collections.defaultdict(list)
for c in CER:
    if at_rule(c):
        RHO[c["data"]].append(float(c["rho_query"]))
RHO = {k: float(np.mean(v)) for k, v in RHO.items()}
AMREP_SETS = [n for n in NAMES if VERDICT[(n, "0")] == "AMRep"]

# --- certificate (Section 6.3)
rho = np.array([float(c["rho_query"]) for c in CER])
err = np.array([float(c["median_rel_error"]) for c in CER])
low = rho <= 0.15
say(f"{len(CER)} cells, rho <= 0.15 in {low.sum()}, error <= 5 % in {(err[low] <= 0.05).sum()} of them, largest {err[low].max():.3f}",
    (len(CER), low.sum(), (err[low] <= 0.05).sum()) == (292, 122, 122) and round(err[low].max(), 3) == 0.034)
say(f"rho > 0.15 in {(~low).sum()}, error <= 5 % in {(err[~low] <= 0.05).sum()} of them",
    ((~low).sum(), (err[~low] <= 0.05).sum()) == (170, 30))
pairs = sum(int(c["pairs"]) for c in CER)
bad = sum(int(c["below_zero"]) + int(c["above_bound"]) for c in CER)
gap = float(np.median([float(c["median_gap_over_bound"]) for c in CER]))
say(f"{pairs} pairs, {bad} outside the bounds, median gap {gap:.3f} of the bound", pairs == 439920 and bad == 0 and round(gap, 2) == 0.05)

# --- the certificate for three kinds of landmarks (Section 6.4, Chapter 7)
CELL = {(r["data"], r["split"], r["tag"], r["length"], r["method"]): r for r in CMP}
KEY = lambda c: (c["data"], c["split"], c["tag"], c["length"])
KIND = {"cover": (CER, "AMRep"), "k-means": ([r for r in LMK if r["landmarks"] == "k-means"], "Nystrom k-means"),
        "uniform": ([r for r in LMK if r["landmarks"] == "uniform"], "Nystrom uniform")}


def cases(kinds):
    """(rho, error, error of RFF, same NN, same NN of RFF, data set, kind) for every case of the given kinds."""
    out = []
    for k in kinds:
        cells, method = KIND[k]
        for c in cells:
            a, f = CELL[KEY(c) + (method,)], CELL[KEY(c) + ("RFF",)]
            out.append((float(c["rho_query"]), float(c["median_rel_error"]), float(f["median_rel_error"]), float(a["same_nn"]),
                        float(f["same_nn"]), c["data"], k, c["length"]))
    return out


for kind, want in (("k-means", (292, 141, 141, 0.045)), ("uniform", (292, 129, 126, 0.063))):
    v = cases([kind])
    acc = [x for x in v if x[0] <= 0.15]
    got = (len(v), len(acc), sum(x[1] <= 0.05 for x in acc), round(max(x[1] for x in acc), 3))
    say(f"{kind} landmarks: {got[0]} cases, rho <= 0.15 in {got[1]}, error <= 5 % in {got[2]} of them, largest {got[3]}", got == want)
allp = pairs + sum(int(c["pairs"]) for c in LMK)
allbad = bad + sum(int(c["below_zero"]) + int(c["above_bound"]) for c in LMK)
gaps = [float(np.median([float(c["median_gap_over_bound"]) for c in LMK if c["landmarks"] == k])) for k in ("k-means", "uniform")]
say(f"{allp} pairs for the three kinds of landmarks, {allbad} outside the bounds; median gap {gaps[0]:.3f} and {gaps[1]:.3f} of the bound",
    allp == 1319760 and allbad == 0 and all(0.025 < g < 0.045 for g in gaps))
both = cases(["cover", "k-means"])
z1 = [x for x in both if x[0] <= 0.15]
z2 = [x for x in both if 0.15 < x[0] <= 0.3]
z3 = [x for x in both if x[0] > 0.3]
fac = float(np.median([x[2] / max(x[1], 1e-12) for x in z1]))
say(f"rho <= 0.15, cover and k-means: {len(z1)} cases, within 5 % in {sum(x[1] <= 0.05 for x in z1)}, closer than RFF in {sum(x[1] < x[2] for x in z1)}, "
    f"median factor {fac:.0f}, same neighbour at least {min(x[3] for x in z1):.2f}, median {np.median([x[3] for x in z1]):.2f}",
    (len(z1), sum(x[1] <= 0.05 for x in z1), sum(x[1] < x[2] for x in z1)) == (263, 263, 263) and 165 < fac < 175
    and round(min(x[3] for x in z1), 2) == 0.84 and np.median([x[3] for x in z1]) == 1.0)
say(f"0.15 < rho <= 0.3: {len(z2)} cases, AMRep closer in {sum(x[1] < x[2] for x in z2)}, median error {np.median([x[1] for x in z2]):.3f}, "
    f"largest {max(x[1] for x in z2):.2f}, same neighbour as often as RFF in {sum(x[3] >= x[4] for x in z2)}",
    (len(z2), sum(x[1] < x[2] for x in z2), sum(x[3] >= x[4] for x in z2)) == (124, 86, 108)
    and round(float(np.median([x[1] for x in z2])), 2) == 0.03 and round(max(x[1] for x in z2), 2) == 0.28)
exc = collections.Counter((x[5], x[6]) for x in z3 if x[1] < x[2])
say(f"rho > 0.3: {len(z3)} cases, RFF closer in {sum(x[1] >= x[2] for x in z3)}, median error {np.median([x[1] for x in z3]):.2f}; exceptions {dict(exc)}",
    (len(z3), sum(x[1] >= x[2] for x in z3)) == (197, 190) and round(float(np.median([x[1] for x in z3])), 2) == 0.31
    and dict(exc) == {("OSULeaf", "cover"): 3, ("PLAID", "k-means"): 3, ("Elephant", "k-means"): 1}
    and all(x[1] > 0.15 and x[2] > 0.15 and x[7] == "64" for x in z3 if x[1] < x[2] and x[5] == "OSULeaf"))

LEN_ALL = collections.defaultdict(list)               # mean error by data set, method and length, farthest-point lengths
for r in CMP:
    if r["tag"] == "fps":
        LEN_ALL[(r["data"], r["method"], int(r["length"]))].append(float(r["median_rel_error"]))
LEN_ALL = {k: float(np.mean(v)) for k, v in LEN_ALL.items()}
RHOL = collections.defaultdict(list)                  # mean certificate by data set, kind of landmarks and length
ERRL = collections.defaultdict(list)
for k in ("cover", "k-means"):
    cells, method = KIND[k]
    for c in cells:
        if c["tag"] == "fps":
            RHOL[(c["data"], k, int(c["length"]))].append(float(c["rho_query"]))
            ERRL[(c["data"], k, int(c["length"]))].append((float(c["median_rel_error"]), float(CELL[KEY(c) + ("RFF",)]["median_rel_error"])))
RHOL = {k: float(np.mean(v)) for k, v in RHOL.items()}
ERRL = {k: tuple(np.mean(np.array(v), 0)) for k, v in ERRL.items()}
first = {k: {n: next((m for m in (64, 256, 1024, 4096) if RHOL.get((n, k, m), 9) <= 0.15), None) for n in NAMES} for k in ("cover", "k-means")}
met = {k: {n: m for n, m in first[k].items() if m} for k in first}
say(f"certificate rule met with cover landmarks at {met['cover']}", met["cover"] == {"ItalyPower": 256, "GunPoint": 64, "OSULeaf": 256,
    "BasicMotions": 256, "CorelDogs": 4096, "Birds": 256, "Musk2": 4096})
say(f"certificate rule met with k-means landmarks at {met['k-means']}", met["k-means"] == {"ItalyPower": 256, "GunPoint": 64, "OSULeaf": 256,
    "BasicMotions": 64, "CorelDogs": 1024, "Birds": 256, "Musk2": 4096})
top = {n: max(m for (a, k, m) in RHOL if a == n and k == "cover") for n in NAMES}
last = {k: {n: RHOL[(n, k, top[n])] for n in NAMES} for k in ("cover", "k-means")}
say("DigitPatches and Musk1 stay above 0.4, and RFF is closer on them at every length, with both kinds of landmarks",
    all(RHOL[(n, k, m)] > 0.4 and ERRL[(n, k, m)][0] > ERRL[(n, k, m)][1] for (n, k, m) in RHOL if n in ("DigitPatches", "Musk1"))
    and round(last["k-means"]["DigitPatches"], 2) == 0.48 and round(last["cover"]["Musk1"], 2) == 0.41)
mid = ("Protein", "JapaneseVowels", "Elephant", "PLAID")
say(f"at the largest length: Protein, JapaneseVowels, Elephant, PLAID end at {[round(last['cover'][n], 2) for n in mid]} (cover) and "
    f"{[round(last['k-means'][n], 2) for n in mid]} (k-means)",
    all(0.15 < last[k][n] <= 0.265 for k in last for n in mid) and [round(last["k-means"][n], 2) for n in mid] == [0.17, 0.22, 0.24, 0.15])
closer = {k: [n for n in NAMES if ERRL[(n, k, top[n])][0] < ERRL[(n, k, top[n])][1]] for k in ("cover", "k-means")}
say(f"at the largest length AMRep is closer than RFF on {len(closer['k-means'])} sets with k-means and {len(closer['cover'])} with cover landmarks",
    len(closer["k-means"]) == 11 and len(closer["cover"]) == 9 and set(NAMES) - set(closer["k-means"]) == {"DigitPatches", "Musk1"})
pk = [(m, RHOL[("PLAID", "k-means", m)], ERRL[("PLAID", "k-means", m)][0]) for m in (64, 256, 1024, 4096)]
say(f"PLAID with k-means landmarks: rho {[round(x[1], 2) for x in pk]}, error {[float(f'{x[2]:.1e}') for x in pk]}",
    [round(x[1], 2) for x in pk] == [0.29, 0.23, 0.20, 0.15] and pk[2][2] < 1e-3 and pk[3][2] < 1e-3 and pk[1][2] > 1e-3)

# --- k-means against cover landmarks by number of landmarks (Section 6.3)
wins, tot, behind = collections.Counter(), collections.Counter(), {}
for n in NAMES:
    for m in (64, 256, 1024, 4096):
        if (n, "AMRep", m) in LEN_ALL and (n, "Nystrom k-means", m) in LEN_ALL:
            c, k = LEN_ALL[(n, "AMRep", m)], LEN_ALL[(n, "Nystrom k-means", m)]
            tot[m] += 1
            wins[m] += k < c
            if k >= c:
                behind[(n, m)] = k - c
other = max(v for key, v in behind.items() if key != ("Musk1", 256))
ahead = {n: LEN_ALL[(n, "AMRep", 4096)] - LEN_ALL[(n, "Nystrom k-means", 4096)] for n in NAMES
         if (n, "AMRep", 4096) in LEN_ALL and LEN_ALL[(n, "Nystrom k-means", 4096)] < LEN_ALL[(n, "AMRep", 4096)]}
say(f"k-means more accurate than the cover at 64, 256, 1,024, 4,096 landmarks on {[f'{wins[m]} of {tot[m]}' for m in (64, 256, 1024, 4096)]}; "
    f"cover ahead by at most {other:.4f} (Musk1 at 256: {behind[('Musk1', 256)]:.3f}); k-means ahead at 4,096 on "
    f"{ {n: round(v, 3) for n, v in ahead.items()} }",
    [(wins[m], tot[m]) for m in (64, 256, 1024, 4096)] == [(13, 13), (10, 13), (7, 11), (2, 11)] and round(other, 4) == 0.0012
    and round(behind[("Musk1", 256)], 3) == 0.013 and sorted(ahead) == ["DigitPatches", "PLAID"] and all(0.075 < v < 0.085 for v in ahead.values()))
fewer = sum(met["k-means"][n] < met["cover"][n] for n in met["cover"])
say(f"k-means landmarks meet the certificate rule with fewer landmarks on {fewer} data sets and with as many on {len(met['cover']) - fewer}",
    fewer == 2 and set(met["cover"]) == set(met["k-means"]) and len(met["cover"]) == 7)

# --- extent of the data (Section 6.3)
E = {r["data"]: {k: float(v) for k, v in r.items() if k != "data"} for r in EXT}
span = {n: e["largest_coordinate"] / e["kernel_width_sd"] for n, e in E.items()}
pl = E["PLAID"]
say(f"PLAID: kernel width {pl['kernel_width_sd']:.3f} sd, largest coordinate {pl['largest_coordinate']:.1f}, {span['PLAID']:.0f} kernel widths "
    f"(others at most {max(v for n, v in span.items() if n != 'PLAID'):.0f}); {pl['landmarks_beyond_3sd']:.2f} of 1,024 cover landmarks beyond 3 sd, "
    f"{pl['obs_beyond_3sd']:.3f} of the observations; gamma eps^2 = {pl['g_eps2']:.0f}",
    (round(pl["kernel_width_sd"], 3), round(pl["largest_coordinate"], 1), round(pl["landmarks_beyond_3sd"], 2), round(pl["obs_beyond_3sd"], 3),
     round(pl["g_eps2"])) == (0.023, 14.8, 0.66, 0.036, 18) and span["PLAID"] > 600 and round(max(v for n, v in span.items() if n != "PLAID")) == 48)

# --- the same pattern on synthetic data (Section 5.2)
with open(os.path.join(R, "exp5_budget.csv")) as f:
    B = [(float(r["rho_query"]), float(r["median_rel_gap"]), float(r["median_rel_error_rff"])) for r in csv.DictReader(f)]
lo_, hi_ = [b for b in B if b[1] < b[2]], [b for b in B if b[1] >= b[2]]
say(f"synthetic budget experiment: AMRep closer in {len(lo_)} configurations, all with rho <= {max(b[0] for b in lo_):.3f} and a loss of at most "
    f"{max(b[1] for b in lo_):.3f}; RFF closer in {len(hi_)}, all with rho >= {min(b[0] for b in hi_):.3f}",
    (len(lo_), len(hi_)) == (12, 18) and max(b[0] for b in lo_) < 0.29 and min(b[0] for b in hi_) > 0.305 and round(max(b[1] for b in lo_), 3) == 0.014)
r4 = [RHO[n] for n in AMREP_SETS]
say(f"cover at gamma eps^2 = 1/4: mean certificate of the query samples from {min(r4):.2f} to {max(r4):.2f} over {len(r4)} data sets",
    (round(min(r4), 2), round(max(r4), 2), len(r4)) == (0.04, 0.53, 11))
eta = lambda t_: float(np.sqrt(1 - np.exp(-2 * t_)))
say(f"a priori bound: eta(1/4) = {eta(0.25):.2f}, eta(1/16) = {eta(1 / 16):.2f}, eta(0.011) = {eta(0.011):.3f}, exp(-1/2) = {np.exp(-0.5):.2f}",
    (round(eta(0.25), 2), round(eta(1 / 16), 2), round(np.exp(-0.5), 2)) == (0.63, 0.34, 0.61) and eta(0.011) < 0.15 < eta(0.012))

# --- the rule (Section 6.2)
e, nn = by_split("median_rel_error"), by_split("same_nn")
hits = collections.Counter()
hits_nn = hits_cert = 0
miss_cert = collections.Counter()
for (name, s), v in VERDICT.items():
    amrep_better = e[(name, s, "AMRep")] < e[(name, s, "RFF")]
    hits[name] += (v == "AMRep") == amrep_better
    hits_nn += (v == "AMRep") == (nn[(name, s, "AMRep")] > nn[(name, s, "RFF")])
    r = [float(c["rho_query"]) for c in CER if c["data"] == name and c["split"] == s and at_rule(c)][0]
    pred = v == "AMRep" and r <= 0.15
    hits_cert += pred == amrep_better
    if pred != amrep_better:
        miss_cert["AMRep" if pred else "RFF"] += 1
say(f"rule hits {sum(hits.values())} of {len(VERDICT)} splits; all five for {sum(v == 5 for v in hits.values())} sets, none for {sum(v == 0 for v in hits.values())}",
    (sum(hits.values()), len(VERDICT), sum(v == 5 for v in hits.values()), sum(v == 0 for v in hits.values())) == (39, 65, 6, 4))
say(f"rule judged by same neighbour hits {hits_nn}", hits_nn == 63)
ser = ["ItalyPower", "GunPoint", "OSULeaf"]
a, f = [ERR[(n, "AMRep")] for n in ser], [ERR[(n, "RFF")] for n in ser]
say(f"series sets: AMRep {min(a):.4f} to {max(a):.4f}, RFF {min(f):.3f} to {max(f):.3f}",
    (round(min(a), 4), round(max(a), 3), round(min(f), 3), round(max(f), 2)) == (0.0014, 0.011, 0.078, 0.35))
say(f"BasicMotions: AMRep {ERR[('BasicMotions', 'AMRep')]:.3f}, RFF {ERR[('BasicMotions', 'RFF')]:.3f}",
    (round(ERR[("BasicMotions", "AMRep")], 3), round(ERR[("BasicMotions", "RFF")], 3)) == (0.010, 0.076))
hd = ["Musk1", "Musk2", "Elephant"]
a, f, r = [ERR[(n, "AMRep")] for n in hd], [ERR[(n, "RFF")] for n in hd], [RHO[n] for n in hd]
say(f"Musk1, Musk2, Elephant: rho {min(r):.2f} to {max(r):.2f}, AMRep {min(a):.2f} to {max(a):.2f}, RFF {min(f):.2f} to {max(f):.2f}",
    (round(min(r), 2), round(max(r), 2), round(min(a), 2), round(max(a), 2), round(min(f), 2), round(max(f), 2)) == (0.36, 0.53, 0.30, 0.38, 0.09, 0.22))
say(f"JapaneseVowels: AMRep {ERR[('JapaneseVowels', 'AMRep')]:.3f}, RFF {ERR[('JapaneseVowels', 'RFF')]:.3f}",
    (round(ERR[("JapaneseVowels", "AMRep")], 3), round(ERR[("JapaneseVowels", "RFF")], 3)) == (0.024, 0.018))
ahead = [n for n in NAMES if NN[(n, "AMRep")] > NN[(n, "RFF")]]
say(f"AMRep keeps the neighbour more often than RFF on {len(ahead)} sets, the sets with verdict AMRep", sorted(ahead) == sorted(AMREP_SETS) and len(ahead) == 11)
da = {n: ACC[(n, "AMRep")] - EXACT[(n, "AMRep")] for n in NAMES}
df = {n: ACC[(n, "RFF")] - EXACT[(n, "RFF")] for n in NAMES}
rest = [n for n in NAMES if n != "Musk2"]
say(f"accuracy minus exact, without Musk2: AMRep within {max(abs(da[n]) for n in rest):.3f}, RFF within {max(abs(df[n]) for n in rest):.3f}; Musk2 {da['Musk2']:.3f} and {df['Musk2']:.3f}",
    max(abs(da[n]) for n in rest) < 0.0135 and max(abs(df[n]) for n in rest) < 0.0245 and round(da["Musk2"], 2) == round(df["Musk2"], 2) == -0.08)
cv = [NN[(n, "cover vector")] for n in NAMES]
am = [NN[(n, "AMRep")] for n in NAMES]
dc = {n: ACC[(n, "cover vector")] - EXACT[(n, "cover vector")] for n in NAMES}
say(f"unwhitened vector: same neighbour {min(cv):.2f} to {max(cv):.2f} (AMRep {min(am):.2f} to {max(am):.2f}), below AMRep on {sum(c < a_ for c, a_ in zip(cv, am))} sets; accuracy within {max(abs(v) for v in dc.values()):.3f}",
    (round(min(cv), 2), round(max(cv), 2), round(min(am), 2), round(max(am), 2)) == (0.27, 0.84, 0.74, 1.0) and all(c < a_ for c, a_ in zip(cv, am))
    and round(max(abs(v) for v in dc.values()), 3) == 0.055 and round(dc["Protein"], 3) == 0.048 and round(dc["Elephant"], 3) == -0.055)

# --- fixed lengths
LEN = collections.defaultdict(list)
for r in CMP:
    if r["tag"] == "fps":
        LEN[(r["data"], r["method"], int(r["length"]))].append(float(r["median_rel_error"]))
LEN = {k: float(np.mean(v)) for k, v in LEN.items()}
low_d = ["ItalyPower", "GunPoint", "OSULeaf", "BasicMotions"]
say("four low-dimensional sets: AMRep below 0.4 % at 256 and below 1e-4 at 1,024; RFF 1.5 to 2.5 % at 4,096",
    all(LEN[(n, "AMRep", 256)] < 0.004 and LEN[(n, "AMRep", 1024)] < 1e-4 for n in low_d)
    and round(min(LEN[(n, "RFF", 4096)] for n in low_d), 3) == 0.015 and round(max(LEN[(n, "RFF", 4096)] for n in low_d), 3) == 0.025)
first = {n: min(m for m in (64, 256, 1024, 4096) if LEN[(n, "AMRep", m)] < LEN[(n, "RFF", m)]) for n in ("CorelDogs", "Protein", "JapaneseVowels", "Birds", "Musk2")}
say(f"first length at which AMRep is ahead of RFF: {first}", first == {"CorelDogs": 1024, "Protein": 4096, "JapaneseVowels": 4096, "Birds": 64, "Musk2": 256})
say("AMRep at 4,096: CorelDogs 0.04 %, Protein 1.0 %, JapaneseVowels 1.2 %; RFF about 1.5 %",
    [round(LEN[(n, "AMRep", 4096)], 4) for n in ("CorelDogs", "Protein", "JapaneseVowels")] == [0.0004, 0.0098, 0.0118]
    and all(0.014 < LEN[(n, "RFF", 4096)] < 0.016 for n in ("CorelDogs", "Protein", "JapaneseVowels")))
say("RFF ahead at every length on DigitPatches and at both lengths on Musk1 and Elephant",
    all(LEN[("DigitPatches", "RFF", m)] < LEN[("DigitPatches", "AMRep", m)] for m in (64, 256, 1024, 4096))
    and all(LEN[(n, "RFF", m)] < LEN[(n, "AMRep", m)] for n in ("Musk1", "Elephant") for m in (64, 256)) and ("Musk1", "AMRep", 1024) not in LEN)
say(f"Birds: AMRep {LEN[('Birds', 'AMRep', 256)]:.3f} at 256 and {LEN[('Birds', 'AMRep', 1024)]:.4f} at 1,024",
    (round(LEN[("Birds", "AMRep", 256)], 3), round(LEN[("Birds", "AMRep", 1024)], 3)) == (0.033, 0.006))
rb = float(np.mean([float(c["rho_query"]) for c in CER if c["data"] == "Birds" and c["tag"] == "fps" and c["length"] == "256"]))
say(f"Birds: rho {rb:.2f} at 256 landmarks", round(rb, 2) == 0.12)
share = [1024 / int(d["database_points"]) for d in DEC if d["data"] == "Musk2"]
say(f"Musk2: 1,024 landmarks are {min(share):.2f} to {max(share):.2f} of the database observations", 0.2 <= min(share) and 1 / 3 < max(share) < 0.4)
say(f"PLAID at 1,024: cover {LEN[('PLAID', 'AMRep', 1024)]:.2f}, uniform {LEN[('PLAID', 'Nystrom uniform', 1024)]:.0e}, k-means {LEN[('PLAID', 'Nystrom k-means', 1024)]:.0e}",
    round(LEN[("PLAID", "AMRep", 1024)], 2) == 0.62 and LEN[("PLAID", "Nystrom uniform", 1024)] < 1.5e-4 and LEN[("PLAID", "Nystrom k-means", 1024)] < 1.5e-4)

# --- landmarks
three = ("AMRep", "Nystrom uniform", "Nystrom k-means")
best_med = collections.Counter(min(three, key=lambda m: ERR[(n, m)]) for n in NAMES)
best_w5 = {n: min(three, key=lambda m: W5[(n, m)]) for n in NAMES}
say(f"smallest median error: {dict(best_med)}", dict(best_med) == {"Nystrom k-means": 13})
say(f"smallest worst-5 % error: cover on {[n for n in NAMES if best_w5[n] == 'AMRep']}, k-means on {sum(v == 'Nystrom k-means' for v in best_w5.values())}",
    [n for n in NAMES if best_w5[n] == "AMRep"] == ["ItalyPower", "OSULeaf", "JapaneseVowels"] and sum(v == "Nystrom k-means" for v in best_w5.values()) == 10)

# --- sparse variants and cost (Section 6.4)
kept, stored = collections.defaultdict(list), collections.defaultdict(list)
for r in CMP:
    if at_rule(r) and r["method"] == "AMRep threshold":
        kept[r["data"]].append(float(r["stored"]) / int(r["length"]))
    if at_rule(r) and r["method"] == "AMRep local":
        stored[r["data"]].append(float(r["stored"]))
kept = {k: float(np.mean(v)) for k, v in kept.items()}
stored = {k: float(np.mean(v)) for k, v in stored.items()}
others = [kept[n] for n in NAMES if n != "PLAID"]
say(f"threshold keeps {min(others):.2f} to {max(others):.2f} of the entries on twelve sets and {kept['PLAID']:.3f} on PLAID",
    (round(min(others), 2), round(max(others), 2), round(kept["PLAID"], 3)) == (0.68, 1.0, 0.015))
fac = {n: ERR[(n, "AMRep threshold")] / ERR[(n, "AMRep")] for n in NAMES}
say(f"threshold raises the error by {fac['OSULeaf']:.1f}, {fac['CorelDogs']:.1f}, {fac['ItalyPower']:.1f} on OSULeaf, CorelDogs, ItalyPower; PLAID {fac['PLAID']:.2f}",
    2.8 < min(fac[n] for n in ("OSULeaf", "CorelDogs", "ItalyPower")) and max(fac[n] for n in ("OSULeaf", "CorelDogs", "ItalyPower")) < 7 and abs(fac["PLAID"] - 1) < 0.02)
loc = {n: ERR[(n, "AMRep local")] / ERR[(n, "AMRep")] for n in NAMES}
say(f"local projection: {min(stored.values()):.0f} to {max(stored.values()):.0f} coefficients, error {min(loc.values()):.2f} to {max(loc.values()):.1f} times the dense one, more than twice on {sum(v > 2 for v in loc.values())} sets",
    (round(min(stored.values())), round(max(stored.values()))) == (25, 345) and 0.95 < min(loc.values()) and round(max(loc.values()), 1) == 5.5 and sum(v > 2 for v in loc.values()) == 6)
speed = [float(c["us_exact_pair"]) / float(c["us_compare"]) for c in COST]
even = [1000 * float(c["ms_embed_amrep"]) / float(c["us_exact_pair"]) for c in COST]
slow = [float(c["ms_embed_amrep"]) / float(c["ms_embed_rff"]) for c in COST]
say(f"comparison {min(speed):.0f} to {max(speed):.0f} times faster than exact MMD", (round(min(speed), -1), round(max(speed), -2)) == (250, 3200))
say(f"embedding costs {min(even):.1f} to {max(even):.0f} exact comparisons, median {np.median(even):.0f}",
    (round(min(even), 1), round(max(even)), round(float(np.median(even)))) == (0.3, 36, 12))
say(f"RFF embeds {min(slow):.1f} to {max(slow):.1f} times faster, median {np.median(slow):.1f}",
    (round(min(slow), 1), round(max(slow), 1), round(float(np.median(slow)), 1)) == (1.5, 3.3, 2.0))

# --- drift (Section 6.5)
D = collections.defaultdict(lambda: collections.defaultdict(list))
for r in DRIFT:
    for k, v in r.items():
        if k not in ("data", "split", "length", "classes_left_out"):
            D[r["data"]][k].append(float(v))
D = {n: {k: float(np.mean(v)) for k, v in d.items()} for n, d in D.items()}
for n, rr, er in (("BasicMotions", 2.2, 59), ("JapaneseVowels", 2.0, 5)):
    a, b = D[n]["rho_left_out"] / D[n]["rho_kept"], D[n]["err_amrep_partial_pool"] / D[n]["err_amrep_full_pool"]
    say(f"{n}: rho of left-out samples {a:.1f} times that of the others, error {b:.0f} times that with the full pool", round(a, 1) == rr and round(b) == er)
rf = [d["err_rff"] for d in D.values()]
say(f"RFF on the left-out classes: {min(rf):.3f} to {max(rf):.3f}", (round(min(rf), 3), round(max(rf), 3)) == (0.025, 0.042))
say("OSULeaf unchanged; PLAID and DigitPatches above 50 % with either pool",
    D["OSULeaf"]["err_amrep_partial_pool"] < 1e-6 and all(min(D[n]["err_amrep_partial_pool"], D[n]["err_amrep_full_pool"]) > 0.5 for n in ("PLAID", "DigitPatches")))

print(f"\n{len(FAILED)} statement(s) failed" if FAILED else "\nall statements hold")
sys.exit(1 if FAILED else 0)
