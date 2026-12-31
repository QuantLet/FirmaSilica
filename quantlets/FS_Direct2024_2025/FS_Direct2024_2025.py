"""AI owner in 2024 and 2025: the simulated change in liability between the preceding and the enacted schedule, from the aggregate files."""
import pandas as pd

for y in (2024, 2025):
    print(pd.read_csv(f"direct_impact_{y}.csv").to_string(index=False))
