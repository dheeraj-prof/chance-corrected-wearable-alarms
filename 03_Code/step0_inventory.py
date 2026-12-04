"""
Inventory of the downloaded archives: file counts, types, sizes, column names and sample
rows. Output: 04_Results/step0_inventory.txt
"""

import io
import os

import paths  # noqa: F401  (creates the output folders)
import zipfile
from collections import Counter

import pandas as pd

# ---- Folder locations (relative to this script) ----
HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(HERE, "..", "02_Data", "raw")
OUT_FILE = os.path.join(HERE, "..", "04_Results", "step0_inventory.txt")

# Words that usually appear in label / survey file names
LABEL_HINTS = ["symptom", "onset", "test", "diagnos", "survey", "label", "covid", "info", "metadata"]

lines = []  # every line of the report is collected here


def log(text=""):
    """Print a line and also keep it for the report file."""
    print(text)
    lines.append(str(text))


def peek_csv(zf, name, n_rows=5):
    """Read only the first rows of one CSV inside the zip and describe it."""
    try:
        with zf.open(name) as f:
            df = pd.read_csv(f, nrows=n_rows)
        log(f"    columns: {list(df.columns)}")
        log("    first rows:")
        for row in df.head(n_rows).to_string(index=False).splitlines():
            log("      " + row)
    except Exception as err:  # some files may not be plain CSV
        log(f"    could not read as CSV: {err}")


def inspect_zip(zf, label):
    """Summarise the contents of one opened zip file."""
    infos = [i for i in zf.infolist() if not i.is_dir()]
    total = sum(i.file_size for i in infos)
    log(f"Archive: {label}")
    log(f"  number of files: {len(infos)}")
    log(f"  total uncompressed size: {total / 1e6:.1f} MB")

    # Count file types by extension
    ext = Counter(os.path.splitext(i.filename)[1].lower() or "(none)" for i in infos)
    log(f"  file types: {dict(ext)}")

    # Show the top-level folder structure
    tops = Counter(i.filename.split("/")[0] for i in infos)
    log(f"  top-level entries (first 15): {list(tops.items())[:15]}")

    # Files that look like labels or surveys
    hint_files = [i.filename for i in infos
                  if any(h in i.filename.lower() for h in LABEL_HINTS)
                  and i.filename.lower().endswith((".csv", ".xlsx", ".txt", ".tsv"))]
    log(f"  possible label/survey files ({len(hint_files)}), first 20:")
    for name in hint_files[:20]:
        log(f"    {name}")

    # Peek into label files first, then a few ordinary CSVs
    csvs = [i.filename for i in infos if i.filename.lower().endswith(".csv")]
    sample = hint_files[:5] + [c for c in csvs if c not in hint_files][:6]
    for name in sample:
        if name.lower().endswith(".csv"):
            log(f"  --- {name}")
            peek_csv(zf, name)

    # Any README or licence text
    for i in infos:
        low = i.filename.lower()
        if "readme" in low or "licen" in low:
            log(f"  --- text file: {i.filename}")
            with zf.open(i.filename) as f:
                log(f.read(3000).decode("utf-8", errors="replace"))

    # Nested zips (open one level deeper)
    for i in infos:
        if i.filename.lower().endswith(".zip"):
            with zf.open(i.filename) as f:
                inner = zipfile.ZipFile(io.BytesIO(f.read()))
                inspect_zip(inner, f"{label} -> {i.filename}")
    log()


def main():
    zips = sorted(f for f in os.listdir(RAW_DIR) if f.lower().endswith(".zip"))
    if not zips:
        log("No zip files found in 02_Data/raw/. Please download the data first.")
    for z in zips:
        path = os.path.join(RAW_DIR, z)
        log(f"=== {z}  ({os.path.getsize(path) / 1e6:.1f} MB on disk)")
        with zipfile.ZipFile(path) as zf:
            inspect_zip(zf, z)

    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nReport saved to {OUT_FILE}")


if __name__ == "__main__":
    main()
