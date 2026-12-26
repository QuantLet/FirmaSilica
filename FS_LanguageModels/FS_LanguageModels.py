"""FS_LanguageModels: runs the scripts of this folder in order, on the aggregate files of the folder.
make_t2_tables.py: writes the tables of the paper as LaTeX"""
import os
import runpy
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
for script in ("make_t2_tables.py",):
    print("==", script)
    runpy.run_path(script, run_name="__main__")
