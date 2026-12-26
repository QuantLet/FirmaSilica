"""FS_Descriptives: runs the scripts of this folder in order, on the aggregate files of the folder.
FS_Descriptives_tables.py: prints the aggregate tables and saves them rounded, with the means per year
FS_Descriptives_heat_figure.py: draws the figure of the paper, as pdf and as png"""
import os
import runpy
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
for script in ("FS_Descriptives_tables.py", "FS_Descriptives_heat_figure.py",):
    print("==", script)
    runpy.run_path(script, run_name="__main__")
