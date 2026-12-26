"""FS_Reassignment: runs the scripts of this folder in order, on the aggregate files of the folder.
make_sol_reassign_table.py: writes the tables of the paper as LaTeX
FS_Reassignment_tables.py: prints the aggregate tables and saves them rounded, with the means per year"""
import os
import runpy
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
for script in ("make_sol_reassign_table.py", "FS_Reassignment_tables.py",):
    print("==", script)
    runpy.run_path(script, run_name="__main__")
