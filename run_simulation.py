import sys, os
import numpy as np
import pickle
import sys
import os
from tqdm import tqdm
from CART import RegressionTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

N_SIM       = 500
N, P        = 50, 5
SD_Y        = 1.0
SD_RAND     = 1.0   
MAX_DEPTH   = 2
MIN_BUCKET  = 2
NGRID        = 10000
NCOARSE      = 200
GRID_W_CONST = 10
REDUCED_DIM  = 1
OUTPUT_FILE = "pvalues.pkl"

## Getting node at given depth 
def get_internal_nodes_at_depth(root, target_depth):
    nodes = []
    queue = [root]
    while queue:
        node = queue.pop(0)
        if node is None or node.terminal:
            continue
        if node.depth == target_depth:
            if node.left is not None and node.right is not None:
                nodes.append(node)
        elif node.depth < target_depth:
            queue.append(node.left)
            queue.append(node.right)
    return nodes


pvalues          = []
n_failed         = 0

for trial in tqdm(range(N_SIM)):

    X = np.random.normal(0, 1, size=(N, P))
    y = np.random.normal(0, 1, size=(N,))

    # Fitting the regression tree
    tree = RegressionTree(
        min_samples_split=50,  
        max_depth=MAX_DEPTH,
        min_bucket=MIN_BUCKET,
    )
    tree.fit(X, y, sd=SD_RAND)


    candidates = get_internal_nodes_at_depth(tree.root, target_depth=1)

    # Making sure the candidate node is not terminal.
    if not candidates:
        n_failed += 1
        continue

    # Choosing the random node
    parent_node = np.random.choice(candidates)


    if (parent_node.terminal
            or parent_node.left is None
            or parent_node.right is None):
        n_failed += 1
        continue
    
    # Performing the inference. There's a function in the RegressionTree class for mean difference between sibling regions.
    result = tree.condl_split_inference(
        node         = parent_node,
        ngrid        = NGRID,
        ncoarse      = NCOARSE,
        grid_w_const = GRID_W_CONST,
        sd           = SD_Y,
        reduced_dim  = REDUCED_DIM
    )

    pivot           = result[0]
    pvalue = 2.0 * min(pivot, 1.0 - pivot)
    pvalues.append(pvalue)


results = {
    "pvalues"          : np.array(pvalues),
    "n_failed"         : n_failed 
}

with open(OUTPUT_FILE, "wb") as f:
    pickle.dump(results, f)
