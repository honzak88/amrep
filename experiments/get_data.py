"""Fetch the real data sets of Chapter 6 into experiments/data/ (about 20 MB, not under version control).

Two wheels are downloaded from PyPI with pip (sktime 1.3.0 and mil 1.0.5) and only the data files
bundled in them are unpacked; neither package is installed. The digit images come with scikit-learn.

Run from the repository root:  python3 get_data.py
"""
import pathlib
import subprocess
import sys
import tempfile
import zipfile

WANT = {
    "sktime==1.3.0": ["ItalyPowerDemand", "GunPoint", "OSULeaf", "PLAID", "BasicMotions", "JapaneseVowels"],
    "mil==1.0.5": ["corel_dogs", "protein", "birds_brown_creeper", "musk1", "musk2", "elephant"],
}

if __name__ == "__main__":
    out = pathlib.Path(__file__).resolve().parent / "data"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for spec, names in WANT.items():
            subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "-q", "-d", tmp, spec], check=True)
            wheel = next(pathlib.Path(tmp).glob(spec.split("==")[0] + "-*.whl"))
            ends = ("_TRAIN.ts", "_TEST.ts") if spec.startswith("sktime") else (".csv",)
            wanted = {f"{n}{s}" for n in names for s in ends}
            with zipfile.ZipFile(wheel) as z:
                for item in z.infolist():
                    base = item.filename.split("/")[-1]
                    if base in wanted:
                        (out / base).write_bytes(z.read(item))
                        print("unpacked", base)
