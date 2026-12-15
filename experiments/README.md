# Experiments of the follow-up study

This folder holds the code that produced every table and figure of the report on the follow-up study,
[arXiv:2612.22417](https://arxiv.org/abs/2612.22417), and the results it produced. The section, table and
figure numbers below refer to that report. The folder does not use the package in `../src`: the scripts rely on
`amrep_reference.py`, a plain implementation that is kept as it was when the tables were made, so that they can
be reproduced exactly.

## Contents

| File | Content |
|---|---|
| `amrep_reference.py` | Reference implementation: kernel, covers, embedding, certificate, sparse variants, random features |
| `exp1_bounds.py` | Section 4.2, Table 4.1: the bounds on synthetic data |
| `exp2_knn.py` | Section 4.3, Table 4.2: nearest neighbours |
| `exp3_samplesize_dependence.py` | Sections 4.4 and 4.5, Tables 4.3 and 4.4: sample size and dependence |
| `exp4_rff.py` | Section 4.6, Table 4.5: comparison with random Fourier features |
| `exp5_dimension.py` | Sections 5.1 and 5.2, Tables 5.1 and 5.2: size of a cover and a landmark budget against dimension |
| `exp6_sparsity.py` | Section 5.4, Tables 5.3 to 5.5: sparse variants |
| `get_data.py`, `realdata.py` | Fetching and loading the thirteen real data sets of Chapter 6 |
| `exp7_real_data.py` | Chapter 6: all measurements on real data, in stages |
| `exp7_report.py` | Tables 6.1 to 6.7 as LaTeX (written to `../paper/generated/`, created if absent) and a text summary |
| `exp7_check.py` | Recomputes every number quoted in the text of Chapters 6 and 7 from the result files |
| `exp7_figures.py` | Figures 6.1 to 6.3 (written to `../paper/figures/`, created if absent) |
| `results/` | Output of the scripts: tables as CSV, printed logs as text |
| `data/` | Created by `get_data.py`; not under version control |

## Running

From the repository root, with NumPy, scikit-learn and matplotlib installed (`pip install ".[experiments]"`
installs them together with the package):

```
python3 experiments/exp1_bounds.py
python3 experiments/exp2_knn.py
python3 experiments/exp3_samplesize_dependence.py
python3 experiments/exp4_rff.py
python3 experiments/exp5_dimension.py
python3 experiments/exp6_sparsity.py               # part C needs scikit-learn

# Chapter 6 (real data): fetch the data once, then run the stages in this order
python3 experiments/get_data.py                    # about 20 MB into experiments/data/
python3 experiments/exp7_real_data.py prepare      # exact MMD for all data sets (about 12 minutes)
python3 experiments/exp7_real_data.py decide       # kernel width and size rule, before any comparison
python3 experiments/exp7_real_data.py compare      # all embeddings at equal length
python3 experiments/exp7_real_data.py drift        # landmarks built without some classes
python3 experiments/exp7_real_data.py certify      # certificate for uniform and k-means landmarks (after compare)
python3 experiments/exp7_real_data.py extent       # extent of the data in kernel widths
python3 experiments/exp7_real_data.py collect      # results/exp7_*.csv
python3 experiments/exp7_report.py                 # tables into ../paper/generated/, summary on the screen
python3 experiments/exp7_check.py                  # checks the numbers quoted in Chapters 6 and 7
python3 experiments/exp7_figures.py                # figures into ../paper/figures/
```

Every stage of `exp7_real_data.py` accepts the names of data sets, for example
`python3 experiments/exp7_real_data.py compare BasicMotions Musk1`, and runs on all thirteen without.

Experiments 1 to 4 take about two minutes together, experiments 5 and 6 about fifteen, experiment 7 about an hour
and a half on two cores.

## Data

Chapters 4 and 5 use synthetic Gaussian mixtures and the handwritten digits bundled with scikit-learn. Chapter 6
uses thirteen public data sets that ship inside scikit-learn, sktime 1.3.0 and mil 1.0.5. `get_data.py` downloads
the two wheels from PyPI and unpacks only the data files; the data are not redistributed here. No network traffic
was used.

## Reproducibility

The files in `results/` were produced with NumPy 2.5.3 and scikit-learn 1.9.1 on Python 3.13. All random draws are
seeded. Rerunning a script reproduces its printed log to the printed digits; the CSV files can differ in the last
digits when the number of threads of the linear-algebra library differs. Timings differ between machines.
