"""FS_ErrorsByYear: runs the scripts of this folder in order, on the aggregate files of the folder.
make_error_heat.py: writes the tables of the paper as LaTeX
FS_ErrorsByYear_filing_gap_figure.py: draws the figure of the paper, as pdf and as png"""
import os
import runpy
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
for script in ("make_error_heat.py", "FS_ErrorsByYear_filing_gap_figure.py",):
    print("==", script)
    runpy.run_path(script, run_name="__main__")
