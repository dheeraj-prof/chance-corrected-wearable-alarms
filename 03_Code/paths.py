"""
Create the data and result folders used by the scripts (relative to the repository root).
Imported by every script, so the folders need not exist in advance.
"""
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for _d in ("02_Data/raw", "02_Data/processed", "04_Results/baselines/phase2",
           "04_Results/pdt", "04_Results/tables", "04_Results/figures"):
    os.makedirs(os.path.join(ROOT, _d), exist_ok=True)
