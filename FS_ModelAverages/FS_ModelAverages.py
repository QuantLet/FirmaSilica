"""FS_ModelAverages: runs the scripts of this folder in order, on the aggregate files of the folder.
make_combine_table.py: writes the tables of the paper as LaTeX"""
import os
import runpy
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
for script in ("make_combine_table.py",):
    print("==", script)
    runpy.run_path(script, run_name="__main__")
