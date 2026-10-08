"""
Published baselines, computed on a STANDARD sklearn random forest:

  - standard MDI : sklearn's RandomForestRegressor.feature_importances_
                   (the canonical Gini/impurity importance everyone compares to)
  - MDI-oob      : Li, Wang, Basu, Kumbier, Yu (NeurIPS 2019), computed here via
                   the Saabas-contribution path form ((mu_child - mu_parent)*y,
                   summed over OOB samples). This is the authors' MDI-oob formula;
                   it is implemented directly (using tree_.value[:, 0, 0]) rather
                   than through their treeinterpreter package, because the package's
                   _predict_tree is fragile to sklearn's tree_.value shape across
                   versions (crashes on some clusters). This implementation was
                   validated against the package to machine precision (~4e-16).

These are the published implementations to compare the RRT methods
(corrected_mdi, corrected_mdi_oob) against. They run on a plain sklearn forest,
NOT on the randomized RRT trees -- that asymmetry is intrinsic: the RRT methods
need the exponential-mechanism randomization, the baselines are the established
measures on the established forest.
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score


def _mdi_oob_sklearn(forest, X, y):
    """MDI-oob (Li et al. 2019) on a fitted sklearn forest, version-robust.

    For each tree, walk every OOB sample down the tree and accumulate, on the
    feature split at each node, (value[child] - value[node]) * y_oob; average over
    OOB samples, then over trees. Equivalent to the authors' treeinterpreter
    `feature_importance(..., type='oob', normalized=False)`.
    """
    X = np.asarray(X)
    y = np.asarray(y).ravel()
    n, p = X.shape
    importances = np.zeros(p)
    n_trees = len(forest.estimators_)

    for tree_idx, tree in enumerate(forest.estimators_):
        in_bag = forest.estimators_samples_[tree_idx]
        oob_idx = np.setdiff1d(np.arange(n), in_bag)
        if len(oob_idx) == 0:
            continue

        t = tree.tree_
        feature = t.feature
        threshold = t.threshold
        children_left = t.children_left
        children_right = t.children_right
        value = t.value[:, 0, 0]            # scalar mean response per node

        contrib = np.zeros(p)
        for i in oob_idx:
            x = X[i]
            node = 0
            while children_left[node] != -1:       # not a leaf
                f = feature[node]
                child = children_left[node] if x[f] <= threshold[node] else children_right[node]
                contrib[f] += (value[child] - value[node]) * y[i]
                node = child
        importances += contrib / len(oob_idx)

    return importances / n_trees


def standard_baselines(X, y, n_estimators=100, max_features=1 / 3,
                       min_samples_leaf=1, max_depth=None, random_state=None):
    """Fit a standard sklearn RF; return importance vectors aligned to feature
    index 0..p-1.

    Returns
    -------
    dict with keys "standard_mdi" and "mdi_oob", each a length-p np.ndarray.
    """
    rf = RandomForestRegressor(
        n_estimators=n_estimators, max_features=max_features,
        min_samples_leaf=min_samples_leaf, max_depth=max_depth,
        bootstrap=True, random_state=random_state,
    )
    rf.fit(X, y)
    standard_mdi = np.asarray(rf.feature_importances_)
    mdi_oob = _mdi_oob_sklearn(rf, X, y)
    return {"standard_mdi": standard_mdi, "mdi_oob": np.asarray(mdi_oob)}


def auc_vs_noise(importance, relevant, p):
    """ROC-AUC of an importance vector (index 0..p-1) at separating the
    `relevant` feature indices from the noise features."""
    labels = np.array([1 if i in relevant else 0 for i in range(p)])
    return roc_auc_score(labels, np.asarray(importance))
