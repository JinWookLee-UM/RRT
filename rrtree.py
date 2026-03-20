import numpy as np
from scipy.interpolate import interp1d
from scipy.stats import f
from scipy.integrate import quad
from scipy.special import logsumexp
import pandas as pd
from utils import reconstruct_Y
from utils import build_P0_P1_P2, compute_m, compute_comp
from utils import _split, get_path_to_root, compute_forest_threshold
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import os
from scipy.interpolate import PchipInterpolator

def fit_trees(arg):

    X, y, min_samples_split, max_depth, min_proportion, min_bucket, tau, max_features = arg
    idxs = np.arange(X.shape[0])
    selected_idxs = np.random.choice(idxs, len(idxs), replace = True)
    OOB_idx = np.setdiff1d(idxs, selected_idxs)
    
    tree = RRTree(min_samples_split = min_samples_split, max_depth = max_depth, 
                            min_proportion= min_proportion, min_bucket = min_bucket, tau = tau, 
                            max_features = max_features)
    tree.fit(X[selected_idxs], y[selected_idxs])
    tree.compute_p_values()

    return tree, OOB_idx

class randomForest:
    def __init__(self, max_depth = None, n_estimators = None, max_features = None, 
                 min_samples_split = None, min_proportion = None,
                 min_bucket = None, tau = None):
        self.max_depth = max_depth
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.min_proportion= min_proportion
        self.min_bucket = min_bucket
        self.tau = tau

    def fit(self, X,y):
        self.X = X
        self.y = y
        self.n = X.shape[0]
        self.estimators = []
        self.oob_indices = []
        self.estimators, self.oob_indices = self.bootstrap_samples(X,y)
        self.mdi, self.corrected_mdi, self.mdi_oob, self.corrected_mdi_bhq, self.corrected_mdi_bhq_oob = self.compute_MDI2()
        self.oob_score = self.compute_oob_score()

    
    
    def bootstrap_samples(self, X, y):
        
        n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", cpu_count())) 

        
        args_list = [(X, y, self.min_samples_split, self.max_depth, self.min_proportion, self.min_bucket, self.tau, 
               self.max_features) for _ in range(self.n_estimators)]
        
            # Running the simulations
        with Pool(processes=n_jobs) as pool:
            simulation_results = list(tqdm(
                pool.imap(fit_trees, args_list),
                total=self.n_estimators
            ))

        # Filtering out any none values
        simulation_results = [r for r in simulation_results if r is not None]

        # Currently a list of (tree, oob_index) tuples
        trees, OOB_idxs =  zip(*simulation_results)

        return trees, OOB_idxs
    
    # Without pool implementation
    # def bootstrap_samples(self, X, y):
    #     trees = []
    #     OOB_idxs = []
    #     for i in tqdm(range(self.n_estimators)):
    #         idxs = np.arange(X.shape[0])
    #         selected_idxs = np.random.choice(idxs, len(idxs), replace = True)
    #         OOB_idx = np.setdiff1d(idxs, selected_idxs)
    #         tree = RRTree(min_samples_split = self.min_samples_split, max_depth = self.max_depth, 
    #                                  min_proportion= self.min_proportion, min_bucket = self.min_bucket, tau = self.tau, 
    #                                  max_features = self.max_features)
    #         tree.fit(X[selected_idxs], y[selected_idxs])
    #         tree.compute_p_values()
    #         trees.append(tree)
    #         OOB_idxs.append(OOB_idx)
        
    #     return trees, OOB_idxs
    
    def predict(self, test_X):

        prediction = []

        for estimator in self.estimators:
            prediction.append(estimator.predict(test_X))
        final_prediction = np.mean(prediction, axis = 0)
        return final_prediction

    def compute_MDI2(self):

        p = self.X.shape[1]

        feature_importance = np.zeros(p)
        corrected_feature_importance = np.zeros(p)
        corrected_feature_importance_bhq = np.zeros(p)

        corrected_mdi_bhq_oob = np.zeros(p)
        mdi_oob = np.zeros(p)

        p_vals = []
        for estimator in self.estimators:
            p_vals.extend(estimator.inter_p_values)
            #p_vals.extend(estimator.quad_p_values)

        threshold = compute_forest_threshold(p_vals, 0.05)

        for estimator, oob_indxs in zip(self.estimators,self.oob_indices):
            corrected_feature_importance_bhq_oob = np.zeros(p)
            feature_importance_oob = np.zeros(p)
            nodes = estimator.predict_nodes(X = self.X[oob_indxs])

            paths = []
            for node in nodes:
                paths.append(get_path_to_root(node))

            for oob_idx, path in enumerate(paths):
                path = path[::-1] 
            
                for idx, node in enumerate(path):
                    if idx + 1 <len(path):
                        if (threshold is not None and node.p_val < threshold) or (threshold is None):
                            corrected_feature_importance_bhq_oob[node.feature_index] += (path[idx+1].value - node.value) * self.y[oob_indxs[oob_idx]]
                        feature_importance_oob[node.feature_index] += (path[idx+1].value - node.value) * self.y[oob_indxs[oob_idx]]
            
            feature_importance_oob /= len(oob_indxs)
            corrected_feature_importance_bhq_oob /= len(oob_indxs)

            corrected_mdi_bhq_oob += corrected_feature_importance_bhq_oob
            mdi_oob += feature_importance_oob    


            internal_nodes = estimator.traverse_internal()

            for node in internal_nodes:
                feature_importance[node.feature_index] += node.impurity_decrease

                if node.p_val < 0.05:
                    corrected_feature_importance[node.feature_index] += node.impurity_decrease
                if (threshold is not None and node.p_val < threshold) or (threshold is None):
                    corrected_feature_importance_bhq[node.feature_index] += node.impurity_decrease

        feature_importance /= len(self.estimators)
        corrected_feature_importance /= len(self.estimators)
        corrected_feature_importance_bhq /= len(self.estimators)
        corrected_mdi_bhq_oob /= len(self.estimators)
        mdi_oob /= len(self.estimators)
            
        fi = sorted(enumerate(feature_importance), key=lambda x: x[1], reverse=True)
        cfi = sorted(enumerate(corrected_feature_importance), key=lambda x: x[1], reverse=True)
        cfi_bhq = sorted(enumerate(corrected_feature_importance_bhq), key=lambda x: x[1], reverse=True)
        cfi_bhq_oob = sorted(enumerate(corrected_mdi_bhq_oob), key=lambda x: x[1], reverse=True)
        fi_oob = sorted(enumerate(mdi_oob), key=lambda x: x[1], reverse=True)
        feature_names = [f"feature_{i+1}" for i in range(len(fi))]
        
        fi_df = pd.DataFrame({
            "Feature": [feature_names[i] for i, _ in fi],
            "Importance": [score for _, score in fi]
        })

        cfi_df = pd.DataFrame({
            "Feature": [feature_names[i] for i, _ in cfi],
            "Importance": [score for _, score in cfi]
        })

        cfi_bhq_df = pd.DataFrame({
            "Feature": [feature_names[i] for i, _ in cfi_bhq],
            "Importance": [score for _, score in cfi_bhq]
        })

        cfi_bhq_oob_df = pd.DataFrame({
            "Feature": [feature_names[i] for i, _ in cfi_bhq_oob],
            "Importance": [score for _, score in cfi_bhq_oob]
        })

        fi_oob_df = pd.DataFrame({
            "Feature": [feature_names[i] for i, _ in fi_oob],
            "Importance": [score for _, score in fi_oob]
        })

        return fi_df, cfi_df, fi_oob_df, cfi_bhq_df, cfi_bhq_oob_df

    def compute_MDI(self):

        p = self.X.shape[1]

        feature_importance = np.zeros(p)
        corrected_feature_importance = np.zeros(p)
        corrected_feature_importance_bhq = np.zeros(p)
        

        corrected_mdi_bhq_oob = np.zeros(p)
        mdi_oob = np.zeros(p)
        threshold = []
        
        for estimator in self.estimators:
            p_vals = []
            #p_vals.extend(estimator.quad_p_values)
            p_vals.extend(estimator.inter_p_values)
            threshold.append(compute_forest_threshold(p_vals, 0.05))

        # threshold = compute_forest_threshold(p_vals, 0.05)
        # Relaxing the bhq threshold
        

        for i, (estimator, oob_indxs) in enumerate(zip(self.estimators,self.oob_indices)):
            corrected_feature_importance_bhq_oob = np.zeros(p)
            feature_importance_oob = np.zeros(p)
            nodes = estimator.predict_nodes(X = self.X[oob_indxs])

            paths = []
            for node in nodes:
                paths.append(get_path_to_root(node))

            for oob_idx, path in enumerate(paths):
                path = path[::-1] 
            
                for idx, node in enumerate(path):
                    if idx + 1 <len(path):
                        if (threshold[i] is not None and node.p_val < threshold[i]) or (threshold[i] is None):
                            corrected_feature_importance_bhq_oob[node.feature_index] += (path[idx+1].value - node.value) * self.y[oob_indxs[oob_idx]]
                        feature_importance_oob[node.feature_index] += (path[idx+1].value - node.value) * self.y[oob_indxs[oob_idx]]
            
            feature_importance_oob /= len(oob_indxs)
            corrected_feature_importance_bhq_oob /= len(oob_indxs)

            corrected_mdi_bhq_oob += corrected_feature_importance_bhq_oob
            mdi_oob += feature_importance_oob    


            internal_nodes = estimator.traverse_internal()

            for node in internal_nodes:
                feature_importance[node.feature_index] += node.impurity_decrease

                if node.p_val < 0.05:
                    corrected_feature_importance[node.feature_index] += node.impurity_decrease
                if (threshold[i] is not None and node.p_val < threshold[i]) or (threshold[i] is None):
                    corrected_feature_importance_bhq[node.feature_index] += node.impurity_decrease

        feature_importance /= len(self.estimators)
        corrected_feature_importance /= len(self.estimators)
        corrected_feature_importance_bhq /= len(self.estimators)
        corrected_mdi_bhq_oob /= len(self.estimators)
        mdi_oob /= len(self.estimators)
            
        fi = sorted(enumerate(feature_importance), key=lambda x: x[1], reverse=True)
        cfi = sorted(enumerate(corrected_feature_importance), key=lambda x: x[1], reverse=True)
        cfi_bhq = sorted(enumerate(corrected_feature_importance_bhq), key=lambda x: x[1], reverse=True)
        cfi_bhq_oob = sorted(enumerate(corrected_mdi_bhq_oob), key=lambda x: x[1], reverse=True)
        fi_oob = sorted(enumerate(mdi_oob), key=lambda x: x[1], reverse=True)
        feature_names = [f"feature_{i+1}" for i in range(len(fi))]
        
        fi_df = pd.DataFrame({
            "Feature": [feature_names[i] for i, _ in fi],
            "Importance": [score for _, score in fi]
        })

        cfi_df = pd.DataFrame({
            "Feature": [feature_names[i] for i, _ in cfi],
            "Importance": [score for _, score in cfi]
        })

        cfi_bhq_df = pd.DataFrame({
            "Feature": [feature_names[i] for i, _ in cfi_bhq],
            "Importance": [score for _, score in cfi_bhq]
        })

        cfi_bhq_oob_df = pd.DataFrame({
            "Feature": [feature_names[i] for i, _ in cfi_bhq_oob],
            "Importance": [score for _, score in cfi_bhq_oob]
        })

        fi_oob_df = pd.DataFrame({
            "Feature": [feature_names[i] for i, _ in fi_oob],
            "Importance": [score for _, score in fi_oob]
        })

        return fi_df, cfi_df, fi_oob_df, cfi_bhq_df, cfi_bhq_oob_df


    def compute_oob_score(self):
        oob_scores = np.zeros(self.n)
        num_trees = np.zeros(self.n)

        for estimator, oob_index in zip(self.estimators, self.oob_indices):
            oob_scores[oob_index] += estimator.predict(self.X[oob_index])
            num_trees[oob_index] += 1

        oob_scores = np.where(num_trees > 0, oob_scores / num_trees, np.nan)
        valid = ~np.isnan(oob_scores)

        r_squared = 1 - np.sum((self.y[valid] - oob_scores[valid])**2) / np.sum((self.y[valid] - np.mean(self.y[valid]))**2)          
        
        return r_squared
    
    

# Class TreeNode from CART.py
class TreeNode:
    def __init__(self, feature_index=None, threshold=None,
                 left=None, right=None, value=None, prev_branch=None,
                 prev_node=None, membership=None, depth=0,
                 randomization=None, sd_rand=1., terminal=None, impurity_decrease = None, p_val = None, 
                 subset_features = None):
        self.feature_index = feature_index  # Index of the feature to split on
        self.threshold = threshold  # Threshold value to split on
        self.left = left  # Left child node
        self.right = right  # Right child node
        self.prev_branch = prev_branch  # List of (j, s, e) depicting a previous branch
        self.prev_node = prev_node
        self.membership = membership
        self.depth = depth
        self.randomization = randomization
        self.sd_rand = sd_rand
        self.terminal = terminal
        self.impurity_decrease = impurity_decrease
        self.p_val = p_val
        self.value = value
        self.subset_features = subset_features

class RRTree:
    def __init__(self, min_samples_split=2, max_depth=float('inf'),
                 min_proportion=0.2, min_bucket=5, tau = 1, max_features = None):
        
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.root = None
        self.min_proportion = min_proportion # Minimum leaf size proportional to number of samples in parent region
        self.min_bucket = min_bucket  #Absolute minimum leaf size
        self.tau = tau
        self.terminal_nodes = []
        self.terminal_parents = []
        self.features = []
        self.quad_p_values = []
        self.inter_p_values = []
        self.selected_split = {}
        self.selected_splits = []
        self.max_features = max_features

    def fit(self, X, y):
        
        self.X = X
        self.y = y
        self.n = X.shape[0]
        self.root = self._build_tree(X, y)

    # Build tree was modified using the idea of recursion from the CART.py algorithm
    # The final node is the root node and from it you can get all the nodes all the way to the terminal nodes
    def _build_tree(self, X, y, depth=0, R_idx=None, prev_branch=None):
    
        if R_idx is None:
            R_idx = np.arange(X.shape[0])
        
        if prev_branch is None:
            prev_branch = []

        if X.shape[0] < max(self.min_samples_split,2) or depth >= self.max_depth:
            value = self._leaf_value(y)
            cur_node = TreeNode(terminal=True, depth=depth, membership=R_idx,
                                prev_branch=prev_branch, value = value)
            self.terminal_nodes.append(cur_node)
            return cur_node

        value = self._leaf_value(y)
        result = self._select_split(X, y, R_idx)

        if result is None:
            value = self._leaf_value(y)
            cur_node = TreeNode(terminal=True, depth=depth, membership=R_idx,
                                prev_branch=prev_branch, value = value)
            self.terminal_nodes.append(cur_node)
            return cur_node

        X_left, y_left, R1_idx, X_right, y_right, R2_idx, feature_indices = result

        feature_idx = self.selected_split["feature_index"]
        threshold = self.selected_split["threshold"]

        left_prev_branch = prev_branch.copy()
        left_prev_branch.append([feature_idx, threshold, 0])  

        right_prev_branch = prev_branch.copy()
        right_prev_branch.append([feature_idx, threshold, 1])  

        left_subtree = self._build_tree(X_left, y_left, depth + 1, R1_idx, left_prev_branch)
        right_subtree = self._build_tree(X_right, y_right, depth + 1, R2_idx, right_prev_branch)

        impurity_decrease = (len(y) / self.n) * np.var(y) - (len(y_left) / self.n) * np.var(y_left) - (len(y_right) / self.n) * np.var(y_right)

        cur_node = TreeNode(
            value = value,
            left=left_subtree,
            right=right_subtree,
            depth=depth,
            terminal=False,
            membership=R_idx,
            prev_branch=prev_branch,
            feature_index=feature_idx,
            threshold=threshold,
            impurity_decrease = impurity_decrease, 
            subset_features = feature_indices
        )


        left_subtree.prev_node = cur_node
        right_subtree.prev_node = cur_node

        
        if left_subtree.terminal and right_subtree.terminal:
            self.terminal_parents.append(cur_node)

        return cur_node

    def predict_node(self, node = None, x = None):
        if node is None:
            node = self.root

        if node.terminal:
            return node
        
        if x[node.feature_index] <= node.threshold:
            return(self.predict_node(node.left, x))
        else:
            return(self.predict_node(node.right, x))
        
    def predict_nodes(self, X = None):
        prediction = []
        
        for i in range(X.shape[0]):

            x = X[i]

            prediction.append(self.predict_node(x=x))

        return np.array(prediction)

    def predict_one(self, node = None, x = None):

        if node is None:
            node = self.root

        if node.terminal:
            return node.value
        
        if x[node.feature_index] <= node.threshold:
            return(self.predict_one(node.left, x))
        else:
            return(self.predict_one(node.right, x))
            
    def predict(self, X = None):

        prediction = []
        
        for i in range(X.shape[0]):

            x = X[i]

            prediction.append(self.predict_one(x=x))

        return np.array(prediction)

    # Function for going through all nodes that have left and right child node
    def traverse_internal(self, node=None, result=None):
    
        if node is None:
            node = self.root
        
        if result is None:
            result = []
        
        if node.terminal:
            return result
        
        result.append(node)
        
        self.traverse_internal(node.left, result)
        self.traverse_internal(node.right, result)
        
        return result

    def compute_p_values(self):

        internal_nodes = self.traverse_internal()

        for node in internal_nodes:

            self.selected_splits = []

            # Index for left child node and right child node
            R1_idx = node.left.membership
            R2_idx = node.right.membership

            # Building matrix
            P0, P1, P2 = build_P0_P1_P2(self.n, R1_idx, R2_idx)

            # Number of data points in node
            m = compute_m(R1_idx, R2_idx)

            # Build components for conditional density 
            obs_r, T, R0, R1, P2Y = compute_comp(self.y, P0, P1, P2, m)

            # Need to get all splits. Go through all prev_branch and get feature index, threshold until you reach parent node.
            # Add all into self.selected_splits and reverse the order. You start from the top. 
            path = get_path_to_root(node)
            path = path[::-1] 
            
            # Direction of current node is in .prev_branch of the node that comes after
            for idx, i in enumerate(path):
                if idx + 1 < len(path):
                    direction = path[idx+1].prev_branch[-1][2]
                else:
                    direction = None

                # Create list for selected_splits for the node
                self.selected_splits.append({
                        "feature_index": i.feature_index,
                        "threshold": i.threshold,
                        "direction": direction,
                        "subset_features": i.subset_features
                    })    
                
            if np.isinf(obs_r) or np.isnan(obs_r):
                # If either P1 @ Y is zero or both P0@Y and P1@Y are zero, in that case, we already know any split is spurious. So we add node.p_val to be 1.
                # If we compute using the quad_conditional_cdf without exception, quad function will run into error. 
                node.p_val = 1
            else:
                # CDF computed using quad
                # F_val_quad = self.quad_conditional_cdf(obs_r, m, R0, R1, P2Y, T)
                F_val_inter = self.inter_conditional_cdf(obs_r, m, R0, R1, P2Y, T)

                # Adding p-value to node
                # node.p_val = 1 - F_val_quad
                node.p_val = 1 - F_val_inter
            

            # CDF computed using interpolation
            # F_val_inter = self.inter_conditional_cdf(obs_r, m, R0, R1, P2Y, T)

            # self.quad_p_values.append(node.p_val)
            self.inter_p_values.append(node.p_val)
            self.features.append(node.feature_index)


    def _leaf_value(self, y):
        return np.mean(y)


    def _compute_split_scores(self, X, y, subset_features = None):

        n_total = len(y)
        sum_total = np.sum(y)
        sum_sq_total = np.sum(y**2)
        sse_total = sum_sq_total - (sum_total**2 / n_total)
        
        raw_scores = []
        possible_splits = []

        if subset_features is not None:
            feature_indices = subset_features
        elif self.max_features is not None:   
            max_features = int(np.ceil(X.shape[1] * self.max_features))
            feature_indices = np.random.choice(X.shape[1], max_features, replace = False)         
        else:
            feature_indices = range(X.shape[1])
        
        num_splits = 0
        total_gain = 0
        # Loop through each feature
        for feature_index in feature_indices:
            
            # Sort data by feature
            sort_idx = np.argsort(X[:, feature_index])
            X_sorted = X[sort_idx, feature_index]
            y_sorted = y[sort_idx]
            
            # Initialize sums
            n_left = 0
            sum_left = 0.0
            sum_sq_left = 0.0
            
            n_right = n_total
            sum_right = sum_total
            sum_sq_right = sum_sq_total

            # Scan through sorted values
            for i in range(n_total - 1):
                

                y_val = y_sorted[i]
                threshold = X_sorted[i]
                
                # Incremental Update
                n_left += 1
                sum_left += y_val
                sum_sq_left += y_val**2
                
                n_right -= 1
                sum_right -= y_val
                sum_sq_right -= y_val**2
                
                if X_sorted[i+1] == threshold:
                    continue

                if self.min_bucket is not None:
                    if n_left < self.min_bucket or n_right < self.min_bucket:
                        continue
                else:
                    min_samples = int(np.floor(n_total * self.min_proportion))
                    if n_left < min_samples or n_right < min_samples:
                        continue
                
                # Computing left and right child node's sum of squared errors
                sse_left = sum_sq_left - (sum_left**2 / n_left)
                sse_right = sum_sq_right - (sum_right**2 / n_right)

                # Calculating information gain
                gain = (sse_total - (sse_left + sse_right)) / np.sqrt(n_total)
                total_gain += gain
                num_splits += 1
            
        if num_splits == 0 or total_gain == 0:                                        
            return [], [], feature_indices 
        
        tau = self.tau / num_splits * total_gain

        

        # Loop through each feature
        for feature_index in feature_indices:
            
            # Sort data by feature
            sort_idx = np.argsort(X[:, feature_index])
            X_sorted = X[sort_idx, feature_index]
            y_sorted = y[sort_idx]
            
            # Initialize sums
            n_left = 0
            sum_left = 0.0
            sum_sq_left = 0.0
            
            n_right = n_total
            sum_right = sum_total
            sum_sq_right = sum_sq_total

            # Scan through sorted values
            for i in range(n_total - 1):
                y_val = y_sorted[i]
                threshold = X_sorted[i]
                
                # Incremental Update
                n_left += 1
                sum_left += y_val
                sum_sq_left += y_val**2
                
                n_right -= 1
                sum_right -= y_val
                sum_sq_right -= y_val**2
                
                if X_sorted[i+1] == threshold:
                    continue

                if self.min_bucket is not None:
                    if n_left < self.min_bucket or n_right < self.min_bucket:
                        continue
                else:
                    min_samples = int(np.floor(n_total * self.min_proportion))
                    if n_left < min_samples or n_right < min_samples:
                        continue
                
                # Computing left and right child node's sum of squared errors
                sse_left = sum_sq_left - (sum_left**2 / n_left)
                sse_right = sum_sq_right - (sum_right**2 / n_right)

                # Calculating information gain
                gain = (sse_total - (sse_left + sse_right)) / np.sqrt(n_total)

                score = (1/tau) * gain
                
                raw_scores.append(score)
                possible_splits.append((threshold, feature_index))
                
        return raw_scores, possible_splits, feature_indices
    
    
    def _select_split(self, X, y, R_idx):

        raw_scores, possible_splits, subset_features = self._compute_split_scores(X, y)      
                
        # This will lead to ending _build_tree
        if not raw_scores:
            return None
            
        # Subtract max to make sure the score does not go into overflow. Ended up happening for very small tau value (0.01)
        raw_scores = np.array(raw_scores)
        max_score = np.max(raw_scores) 
        stable_scores = np.exp(raw_scores - max_score)
        scores_norm = stable_scores / np.sum(stable_scores)

        # Selecting the split
        idxs = np.arange(len(possible_splits))
        selected_idx = np.random.choice(idxs, p=scores_norm)

        # Retrieving threshold and feature index for chosen split
        threshold, feature_index = possible_splits[selected_idx]
        
        #Assigning selected feature_index
        self.selected_split["feature_index"] = feature_index

        #Assigning selected threshold
        self.selected_split["threshold"] = threshold

        #Assigning X and Y to selected left and right regions
        X_left, y_left, X_right, y_right, R1_idx, R2_idx= _split(X, y, R_idx, feature_index, threshold)

        return X_left, y_left, R1_idx, X_right, y_right, R2_idx, subset_features
        
    

    def selection_prob(self, X, y_reconstructed):
        
        log_selection_probs = []
        current_X = X
        current_R_idx = np.arange(X.shape[0])

        for split in self.selected_splits:
            
            # Recalculate all scores and possible splits based on reconstructed Y
            raw_scores, possible_splits, _ = self._compute_split_scores(current_X, y_reconstructed, split["subset_features"])

            # Initialize the selection score            
            chosen_score = None
            
            # Locate the split and compute the selection probability 
            for score, (threshold, feature) in zip(raw_scores, possible_splits):
                if feature == split["feature_index"] and np.isclose(threshold, split["threshold"]):
                    chosen_score = score
                    break
    
            # Put log over the selection probability
            current_log_prob = chosen_score - logsumexp(raw_scores)
            
            # Add it to the list of p-values for each depth
            log_selection_probs.append(current_log_prob)

            # Continue the split
            X_left, y_left, X_right, y_right, R1_idx, R2_idx =  _split(current_X, y_reconstructed, current_R_idx, split["feature_index"], split["threshold"])
            
            direction = split["direction"]

            # If direction is 0, you go left
            if direction == 0:
                current_X = X_left
                y_reconstructed = y_left
                current_R_idx = R1_idx

            # If direction is 1, you go right
            else:
                current_X = X_right
                y_reconstructed = y_right
                current_R_idx = R2_idx
                    
        # Converting to array for cumsum
        log_prob_array = np.array(log_selection_probs)
        
        # Cumulative sum to compute probabilities across each depth
        sum_log_probs = np.sum(log_prob_array)
        
        # Exponentiate to real probabilities
        return np.exp(sum_log_probs)
    
    # Computing cdf using the quad function 
    def quad_conditional_cdf(self, obs_r, m, R0, R1, P2Y, T):

        def integrand(r):
            y_reconstructed =  reconstruct_Y(r, R0, R1, P2Y, T, m)

            # Note I want the final probability: the cumsum of all probabilities. Quad_vec takes an array, but no equivalent argument for points
            probability = self.selection_prob(self.X, y_reconstructed)
            return f.pdf(r, 1, m-2) * probability

        num = quad(integrand, 0, obs_r, points = [0])[0]

        # Separate denominator. Best to let quad compute the singularity and asymptotic tail separately.
        den_1 = quad(integrand, 0, 1, points=[0])[0]
        den_2 = quad(integrand, 1, np.inf)[0]
        den = den_1 + den_2

        return num / den

    # Computing cdf using the interpolation method
    def inter_conditional_cdf(self, obs_r, m, R0, R1, P2Y, T, ngrid=10000, ncoarse=30):
        
        # Manually adjusting grid_width. Do you calculate 99.5th percentile on the uncorrected f_density?
        grid_width = f.ppf(0.995, dfn=1, dfd=m-2) 
        # Using a squared grid to assign more points near zero and less to the right. The density goes to infinity at zero
        sqrt_grid = np.linspace(np.sqrt(0.00001), np.sqrt(grid_width), ngrid)
        grid = sqrt_grid ** 2  
        
        # linear coarse grid
        # eval_grid = np.linspace(0.00001, grid_width, ncoarse)

        # squared coarse grid
        sqrt_eval = np.linspace(np.sqrt(0.00001), np.sqrt(grid_width), ncoarse)
        eval_grid = sqrt_eval ** 2
        
        # F-density pre-correction
        f_den = f.logpdf(x=grid, dfn = 1, dfd = (m - 2))

        sel_probs_coarse = np.zeros(ncoarse)

        for i, r in enumerate(eval_grid):
            y_reconstructed = reconstruct_Y(r, R0, R1, P2Y, T, m)
            sel_probs_coarse[i] = self.selection_prob(self.X, y_reconstructed)

        interpolation = interp1d(eval_grid, sel_probs_coarse,
                            kind='linear',
                            axis = 0,
                            bounds_error=False,
                            fill_value=(sel_probs_coarse[0], sel_probs_coarse[-1]))
        
        sel_probs_dense = interpolation(grid)

        # Cubic polynomial between coarse points instead of lines
        # interpolation = PchipInterpolator(eval_grid, sel_probs_coarse,
        # extrapolate=False)                                                            
        # sel_probs_dense = np.clip(interpolation(grid), 0, None)
   
        corrected_prob = f_den + np.log(sel_probs_dense)   
        final_prob = np.exp(corrected_prob)

        # Instead of rectangles, use trapezoid to approximate area under the curve.
        denom = np.trapezoid(final_prob, grid)

        # Calculating numerator. 
        # If/else here is a safety check in case there is less than two points below obs_r. You need at least two points to compute area of trapezoid!
        if np.sum(grid <= obs_r) < 2: # If there is actually one or zero point here, area = 0.
            num = 0.0 
        else:  # Otherwise, calculate area from 0 to observed r
            num = np.trapezoid(final_prob[grid <= obs_r], grid[grid <= obs_r])

        return (num / denom)