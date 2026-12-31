import pandas as pd
d = pd.read_csv("level_check_collections_20261212.csv")
print(d.to_string(index=False))
