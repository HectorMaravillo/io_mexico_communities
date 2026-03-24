# ===========================================================
# PACKAGES
# ===========================================================
import igraph as ig
import pandas as pd

from pathlib import Path
from community_detection import leiden_algorithm, export_dictionary

# ===========================================================
# VARIABLES
# ===========================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" 
RESULTS_DIR = BASE_DIR / "results"


# ===========================================================
# MAIN
# ===========================================================

# Import graph (.graphml)
print("Importing graph...")
g = ig.Graph.Read_GraphML(str(DATA_DIR) + "\\mexico_2018_network_norm.graphml")
print("Graph imported successfully")

# Import matrix (.csv)
print("Importing matrix...")
df = pd.read_csv(DATA_DIR / "mexico_2018_adj_norm.csv",
                 index_col = 0)
print("matrix imported successfully")
# Create multindex and multicolumns
df.index = df.index.str.strip().str.split(" - ", expand=True)
df.columns = df.columns.str.strip().str.split(" - ", expand=True)


print("Order: ", g.vcount())
print("Size: ", g.ecount())
print("Directed: ", g.is_directed())
print("Node Attributes: ", g.vs.attributes())
print("Edge Attributes: ", g.es.attributes())


n_iterations = 100
modularity_max = -1
for seed in range(n_iterations):
    print("it: ", seed)
    p, t = leiden_algorithm(g, seed = seed)
    if p.modularity > modularity_max:
        modularity_max = p.modularity 
        best_partition = p
        best_seed = seed
        clusters = len(p)

print("Saving results")
results = {"modularity": modularity_max,
           "seed": best_seed,
           "clusters": clusters}
export_dictionary({i: k for i, k in enumerate(results.keys())},
                  RESULTS_DIR / "results.csv")
export_dictionary(results, RESULTS_DIR / "results.csv")

print("Saving membership vector")
with open(RESULTS_DIR / "membership_vector.txt", "w") as f:
    for num in p.membership:
        f.write(f"{num}\n")


