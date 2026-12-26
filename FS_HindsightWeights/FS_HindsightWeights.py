"""FS_HindsightWeights: runs the scripts of this folder in order, on the aggregate files of the folder.
mixture.py: solves the linear programmes and writes mixture.csv"""
import os
import runpy
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
for script in ("mixture.py",):
    print("==", script)
    runpy.run_path(script, run_name="__main__")
