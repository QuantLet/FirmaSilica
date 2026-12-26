"""FS_GainsByKindOfYear: runs the scripts of this folder in order, on the aggregate files of the folder.
make_models_table.py: writes the tables of the paper as LaTeX
make_models_annual_table.py: writes the tables of the paper as LaTeX
FS_GainsByKindOfYear_models_gain_figure.py: draws the figure of the paper, as pdf and as png"""
import os
import runpy
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
for script in ("make_models_table.py", "make_models_annual_table.py", "FS_GainsByKindOfYear_models_gain_figure.py",):
    print("==", script)
    runpy.run_path(script, run_name="__main__")
