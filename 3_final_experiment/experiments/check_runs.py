
import pandas as pd
from simulation import run_one

stored = pd.read_csv("results.csv")
stored = stored.set_index("seed") #we don't reuse seeds 


tests = [(1000, {}), (1100, {"rules": ()}), (1303, {"repulsion": 0.3}),
         (1800, {"orientation": 1.5}), (1900, {"orientation": 1.0}), (2100, {"attraction": 4.0})]


for seed, settings in tests:
    new = run_one(seed, **settings)["outcome"]
    old = stored.loc[seed, "outcome"]
    print("seed", seed, "stored %.6f" % old, "new %.6f" % new, "OK" if abs(old - new) < 1e-9 else "DIFFERENT")
