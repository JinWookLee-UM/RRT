import numpy as np
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import roc_auc_score


def _mdi_oob_sklearn(forest, X, y):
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
        value = t.value[:, 0, 0]         

        contrib = np.zeros(p)
        for i in oob_idx:
            x = X[i]
            node = 0
            while children_left[node] != -1:    
                f = feature[node]
                child = children_left[node] if x[f] <= threshold[node] else children_right[node]
                contrib[f] += (value[child] - value[node]) * y[i]
                node = child
        importances += contrib / len(oob_idx)

    return importances / n_trees


def standard_baselines(X, y, n_estimators=100, max_features=1 / 3,
                       min_samples_leaf=1, max_depth=None, random_state=None,
                       compute_oob=True):

    # features per split = ceil(p * fraction)
    if isinstance(max_features, float):
        max_features = int(np.ceil(np.asarray(X).shape[1] * max_features))

    rf = BaggingRegressor(
        estimator=DecisionTreeRegressor(max_features=max_features,
                                        min_samples_leaf=min_samples_leaf,
                                        max_depth=max_depth),
        n_estimators=n_estimators, max_samples=0.7, bootstrap=False,
        random_state=random_state,
    )
    rf.fit(X, y)
    standard_mdi = np.mean([tree.feature_importances_ for tree in rf.estimators_], axis=0)
    standard_mdi_raw = np.mean([tree.tree_.compute_feature_importances(normalize=False)
                                for tree in rf.estimators_], axis=0)
    mdi_oob = _mdi_oob_sklearn(rf, X, y) if compute_oob else None
    return {"standard_mdi": standard_mdi, "standard_mdi_raw": standard_mdi_raw,
            "mdi_oob": None if mdi_oob is None else np.asarray(mdi_oob)}


def auc_vs_noise(importance, relevant, p):

    labels = np.array([1 if i in relevant else 0 for i in range(p)])
    return roc_auc_score(labels, np.asarray(importance))
