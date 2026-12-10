"""Real data sets whose objects are samples (sets of observations), for Chapter 6.

Every data set is returned as a dictionary with
    P      all observations, one row each (standardised per feature over the whole data set)
    off    index of the first observation of every sample
    n      size of every sample
    y      class label of every sample (integers from 0)
Run get_data.py once to fetch the files into experiments/data/.
"""
import csv
import pathlib

import numpy as np

DATA = pathlib.Path(__file__).resolve().parent / "data"

# name: (kind, source file stem, description)
SETS = {
    "ItalyPower": ("pairs", "ItalyPowerDemand", "electricity demand curves"),
    "GunPoint": ("pairs", "GunPoint", "hand trajectories"),
    "OSULeaf": ("pairs", "OSULeaf", "leaf outlines"),
    "PLAID": ("pairs", "PLAID", "appliance current signatures"),
    "BasicMotions": ("series", "BasicMotions", "motion sensor readings"),
    "CorelDogs": ("bags", "corel_dogs", "image segments"),
    "Protein": ("bags", "protein", "protein sequence windows"),
    "JapaneseVowels": ("series", "JapaneseVowels", "speech frames"),
    "DigitPatches": ("digits", "", "patches of digit images"),
    "Birds": ("bags", "birds_brown_creeper", "audio segments"),
    "Musk1": ("bags", "musk1", "molecule conformations"),
    "Musk2": ("bags", "musk2", "molecule conformations"),
    "Elephant": ("bags", "elephant", "image segments"),
}
MAX_LEN = 150      # longer series are thinned to this many points


def _read_ts(stem):
    """Series of a .ts file pair (TRAIN and TEST): list of arrays (length x dimensions) and labels."""
    series, labels = [], []
    for part in ("TRAIN", "TEST"):
        data = False
        for line in open(DATA / f"{stem}_{part}.ts", encoding="utf-8", errors="replace"):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.lower().startswith("@data"):
                data = True
                continue
            if data:
                *dims, lab = s.split(":")
                series.append(np.array([[float(v) for v in dim.split(",")] for dim in dims]).T)
                labels.append(lab)
    return series, labels


def _thin(x):
    if len(x) <= MAX_LEN:
        return x
    return x[np.linspace(0, len(x) - 1, MAX_LEN).round().astype(int)]


def _samples(name):
    kind, stem, _ = SETS[name]
    if kind == "digits":
        from sklearn.datasets import load_digits
        d = load_digits()
        img = d.images / 16.0
        T = np.empty((len(img), 25, 18))
        j = 0
        for r in range(5):
            for c in range(5):
                T[:, j, :16] = img[:, r:r + 4, c:c + 4].reshape(len(img), 16)
                T[:, j, 16], T[:, j, 17] = r / 4.0, c / 4.0
                j += 1
        return list(T), [str(t) for t in d.target]
    if kind == "bags":
        bags, labels, order = {}, {}, []
        for row in csv.reader(open(DATA / f"{stem}.csv", encoding="utf-8", errors="replace")):
            if not row:
                continue
            if row[1] not in bags:
                bags[row[1]] = []
                labels[row[1]] = row[0]
                order.append(row[1])
            bags[row[1]].append([float(v) for v in row[2:]])
        return [np.array(bags[b]) for b in order], [labels[b] for b in order]
    series, labels = _read_ts(stem)
    series = [_thin(s) for s in series]
    if kind == "pairs":         # a univariate series becomes the set of its pairs of consecutive values
        series = [np.column_stack([s[:-1, 0], s[1:, 0]]) for s in series]
    return series, labels


def load(name):
    samples, labels = _samples(name)
    P = np.vstack(samples).astype(float)
    sd = P.std(0)
    P = (P - P.mean(0)) / np.where(sd > 0, sd, 1.0)
    n = np.array([len(s) for s in samples])
    classes = sorted(set(labels))
    return {"name": name, "P": P, "off": np.r_[0, np.cumsum(n)[:-1]], "n": n,
            "y": np.array([classes.index(l) for l in labels]), "what": SETS[name][2]}


if __name__ == "__main__":
    print(f"{'data set':<16}{'samples':>8}{'classes':>8}{'d':>5}{'points':>9}{'median size':>12}{'min':>5}{'max':>6}  content")
    for name in SETS:
        D = load(name)
        print(f"{name:<16}{len(D['n']):>8}{D['y'].max() + 1:>8}{D['P'].shape[1]:>5}{len(D['P']):>9}"
              f"{int(np.median(D['n'])):>12}{D['n'].min():>5}{D['n'].max():>6}  {D['what']}")
