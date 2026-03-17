import numpy as np
from scipy.interpolate import interp1d
from scipy.stats import f
from scipy.integrate import quad
import time


class RRTree:
    def __init__(self, min_samples_split=2, max_depth=float('inf'),
                 min_proportion=0.2, min_bucket=5, tau = 1):
        
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.root = None
        self.min_proportion = min_proportion # Minimum leaf size proportional to number of samples in parent region
        self.min_bucket = min_bucket  #Absolute minimum leaf size
        self.tau = tau

    def fit(self, X, y):
        
        self.X = X
        self.y = y
        self.n = X.shape[0]
        self.root = self._build_tree(X, y)


    def _build_tree(self, X, y, depth=0):
        
        # Importing helper functions from utils.py
        from utils import ( build_P0_P1_P2, compute_m, compute_comp, naive_conditional_cdf)

        num_samples, num_features = X.shape
        self.X = X
        self.y = y

        # Defined to account for when no splits ever occur and the return values are not assigned.
        F_val_quad, F_val_inter, F_val_naive = None, None, None
        time_quad, time_inter = 0, 0
        split_occurred = False

        while num_samples >= max(self.min_samples_split, 2) and depth <= self.max_depth:
            selected_split = self._select_split(self.X, self.y, num_features)

            # Branching will stop if no more splits can be made according to condition in _select_split
            if selected_split is None:
                break

            split_occured = True
        
            R1_idx = selected_split["R1_idx"]
            R2_idx = selected_split["R2_idx"]
            P0,P1,P2 = build_P0_P1_P2(self.n, R1_idx, R2_idx)
            m = compute_m(R1_idx, R2_idx)
            obs_r, T, R0, R1, P2Y = compute_comp(self.y, P0, P1, P2, m)              

            # Improvement: Currently computes cdf for right-most terminal region. 
            # Modify to record all p-values for every split made by tree.
            
            # CDF computed using quad
            start_q = time.perf_counter()
            F_val_quad = self.conditional_cdf(obs_r, m, selected_split, R0, R1, P2Y, T)
            end_q = time.perf_counter()
            time_quad = end_q - start_q

            # CDF computed using interpolation
            start_i = time.perf_counter()
            F_val_inter = self.inter_conditional_cdf(obs_r, m, selected_split, R0, R1, P2Y, T)
            end_i = time.perf_counter()
            time_inter = end_i - start_i
            
            # CDF computed with no correction 
            F_val_naive = naive_conditional_cdf(obs_r, m)

            depth = depth + 1

            # Continue to split on the leaf on the right
            self.X = selected_split["X_right"] 
            self.y = selected_split["y_right"]
            self.n = self.X.shape[0]
            num_samples, num_features = self.X.shape
        
        if not split_occurred:
            return None

        return [1-F_val_quad, 1-F_val_inter, 1-F_val_naive, time_quad, time_inter]

    
    def _select_split(self, X, y, num_features):
        
        # Importing helper functions from utils.py
        from utils import _split, _calculate_information_gain
        
        selected_split = {}
        num_sample = X.shape[0]
        min_proportion = self.min_proportion
        idxs = []
        scores = []
        
        # Override min_proportion if min_bucket is set (min_bucket takes priority)
        # Deciding the split index (Assessing from index: start to index: end)
        if self.min_bucket is not None:
            start = self.min_bucket - 1
            end = num_sample - self.min_bucket
        else:
            start = int(np.floor(num_sample * min_proportion)) - 1
            end = num_sample - int(np.floor(num_sample * min_proportion)) 

        # Evaluating over each split
        for feature_index in range(num_features):
            feature_values = X[:, feature_index]
            feature_values_sorted = feature_values.copy()
            feature_values_sorted.sort()
            
            for i in range(start, end):
                threshold = feature_values_sorted[i]
                X_left, y_left, X_right, y_right, R1_idx, R2_idx = _split(X, y, feature_index, threshold)

                # Making sure leaves have minimum number of samples
                if self.min_bucket is not None:
                    check = (len(X_left) >= self.min_bucket) and (len(X_right) >= self.min_bucket)
                else: 
                    min_left  = int(np.floor(num_sample * self.min_proportion))
                    min_right = int(np.floor(num_sample * self.min_proportion))
                    check = (len(X_left) >= min_left) and (len(X_right) >= min_right)

                if not check:
                    continue
                    
                idx = (threshold, feature_index)  
                G_f_i = _calculate_information_gain(y, y_left, y_right)
                score = (1/self.tau) * G_f_i
                scores.append(score)
                idxs.append(idx)

        # This will lead to ending _build_tree
        if len(scores) == 0:
            return None
            
        # Subtract max to make sure the score does not go into overflow. Ended up happening for very small tau value (0.01)
        raw_scores = np.array(scores)
        max_score = np.max(raw_scores) 
        stable_scores = np.exp(raw_scores - max_score)
        scores_norm = stable_scores / np.sum(stable_scores)

        #Use this index to select split.
        index = range(len(idxs))

        #Selecting the split 
        selected_split_idx = np.random.choice(index,1,p=scores_norm)[0]
        
        #Assigning selected feature_index
        feature_index = idxs[selected_split_idx][1]
        selected_split["feature_index"] = feature_index

        #Assigning selected threshold
        threshold = idxs[selected_split_idx][0] 
        selected_split["threshold"] = threshold

        #Assigning X and Y to selected left and right regions
        X_left, y_left, X_right, y_right, R1_idx, R2_idx = _split(X, y, feature_index, threshold)
        selected_split["X_left"] = X_left
        selected_split["y_left"] = y_left
        selected_split["X_right"] = X_right
        selected_split["y_right"] = y_right
        selected_split["R1_idx"] = R1_idx
        selected_split["R2_idx"] = R2_idx

        #Assigning threshold and feature_index tuple of all possible splits
        selected_split["all_splits"] = idxs
        
        return selected_split

    def selection_prob(self, X, y_reconstructed, selected_split):

        #Importing helper functions from utils.py
        from utils import (_split, _calculate_information_gain)
        
        X_left, recon_y_left, X_right, recon_y_right, R1_idx, R2_idx = _split(X, y_reconstructed, selected_split["feature_index"], selected_split["threshold"])
        G = _calculate_information_gain(y_reconstructed, recon_y_left, recon_y_right) 
        num =  (1/self.tau) * G
        
        raw_scores = []
        for threshold, feature_idx, in selected_split["all_splits"]:
            X_left, recon_y_left, X_right, recon_y_right, R1_idx, R2_idx = _split(X, y_reconstructed, feature_idx, threshold)
            G = _calculate_information_gain(y_reconstructed, recon_y_left, recon_y_right)
            raw_scores.append((1/self.tau) * G)
        
        # Likewise subtracting the max to prevent overflow for small tau values. The ratio should still be the same.
        raw_scores = np.array(raw_scores)
        max_score = np.max(raw_scores)

        num = np.exp(num - max_score)
        denom = np.sum(np.exp(raw_scores - max_score))
        
        return num/denom 

    
    # Computing cdf using the quad function 
    def conditional_cdf(self, obs_r, m, selected_split, R0, R1, P2Y, T):

        #Importing helper functions from utils.py
        from utils import reconstruct_Y

        def integrand(r):
            y_reconstructed =  reconstruct_Y(r, R0, R1, P2Y, T, m)
            probability = self.selection_prob(self.X, y_reconstructed, selected_split)
            return f.pdf(r, 1, m-2) * probability

        num = quad(integrand, 0, obs_r)[0]
        den = quad(integrand, 0, np.inf)[0]

        return num / den

    
    # Computing cdf using the interpolation method
    def inter_conditional_cdf(self, obs_r, m, selected_split, R0, R1, P2Y, T, grid_width = 25, ngrid=5000, ncoarse=50):

        #Importing helper functions from utils.py
        from utils import reconstruct_Y

        grid = np.linspace(0.00001, grid_width, ngrid)       # dense grid
        eval_grid = np.linspace(0.00001, grid_width, ncoarse)  # coarse grid

        log_prior = f.logpdf(x=grid, dfn = 1, dfd = (m - 2))

        sel_probs = np.zeros(ncoarse)

        for i, r in enumerate(eval_grid):
            y_reconstructed = reconstruct_Y(r, R0, R1, P2Y, T, m)
            sel_prob = self.selection_prob(self.X, y_reconstructed, selected_split)
            sel_probs[i] = sel_prob

        interpolation = interp1d(eval_grid, sel_probs,
                            kind='quadratic',
                            bounds_error=False,
                            fill_value='extrapolate')
        sel_probs = interpolation(grid)
        log_post = log_prior + np.log(sel_probs)
        
        posterior = np.exp(log_post)

        sum = 0
        num = 0
        for g in range(ngrid):
            sum += posterior[g]
            if grid[g] <= obs_r:
                num += posterior[g]
                
        return num/sum