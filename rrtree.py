import numpy as np
from scipy.interpolate import interp1d
from scipy.stats import f
from scipy.integrate import quad_vec
import time
from utils import reconstruct_Y
from utils import build_P0_P1_P2, compute_m, compute_comp, naive_conditional_cdf
from utils import _split, _calculate_information_gain


class RRTree:
    def __init__(self, min_samples_split=2, max_depth=float('inf'),
                 min_proportion=0.2, min_bucket=5, tau = 1):
        
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.root = None
        self.min_proportion = min_proportion # Minimum leaf size proportional to number of samples in parent region
        self.min_bucket = min_bucket  #Absolute minimum leaf size
        self.tau = tau
        self.selected_splits = []

    def fit(self, X, y):
        
        self.X = X
        self.y = y
        self.n = X.shape[0]
        self.root = self._build_tree(X, y)


    def _build_tree(self, X, y, depth=0):
        
        current_X = X
        current_y = y
       
        # Defined to account for when no splits ever occur and the return values are not assigned.
        F_val_quad, F_val_inter, F_val_naive = None, None, None
        time_quad, time_inter = 0, 0
        split_occurred = False

        R_idx = np.arange(X.shape[0])
        depth = 0

        while current_X.shape[0] >= max(self.min_samples_split, 2) and depth <= self.max_depth:
            result = self._select_split(current_X, current_y, R_idx, current_X.shape[1])

            # Branching will stop if split is invalid according to condition in _select_split
            if result is None: 
                break
            
            current_X, current_y, R_idx = result
            split_occured = True
            depth = depth + 1


        final_split = self.selected_splits[-1]

        # The final left child node is our terminal region of interest
        R1_idx = final_split["R1_idx"]
        R2_idx = final_split["R2_idx"] 

        # Compute all components for pivot and test statistic
        P0,P1,P2 = build_P0_P1_P2(self.n, R1_idx, R2_idx)
        m = compute_m(R1_idx, R2_idx)
        obs_r, T, R0, R1, P2Y = compute_comp(self.y, P0, P1, P2, m)              

        # Improvement: Currently computes cdf for right-most terminal region. 
        # Modify to record all p-values for every split made by tree.
        
        # CDF computed using quad
        start_q = time.perf_counter()
        F_val_quad = self.quad_conditional_cdf(obs_r, m, R0, R1, P2Y, T)
        end_q = time.perf_counter()
        time_quad = end_q - start_q

        # CDF computed using interpolation
        start_i = time.perf_counter()
        F_val_inter = self.inter_conditional_cdf(obs_r, m, R0, R1, P2Y, T)
        end_i = time.perf_counter()
        time_inter = end_i - start_i
        
        # CDF computed with no correction 
        F_val_naive = naive_conditional_cdf(obs_r, m)
        
        if not split_occurred:
            return None

        return [1-F_val_quad, 1-F_val_inter, 1-F_val_naive, time_quad, time_inter]

    
    def _select_split(self, X, y, R_idx, num_features):
              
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
                X_left, y_left, X_right, y_right, R1_idx, R2_idx = _split(X, y, R_idx, feature_index, threshold)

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
        X_left, y_left, X_right, y_right, R1_idx, R2_idx= _split(X, y, R_idx, feature_index, threshold)
        selected_split["X_left"] = X_left
        selected_split["y_left"] = y_left
        selected_split["X_right"] = X_right
        selected_split["y_right"] = y_right
        selected_split["R1_idx"] = R1_idx
        selected_split["R2_idx"] = R2_idx

        #Assigning threshold and feature_index tuple of all possible splits
        selected_split["all_splits"] = idxs

        self.selected_splits.append(selected_split)

        # Continue to split on the leaf on the right
        return X_right, y_right, R2_idx
        


    def selection_prob(self, X, y_reconstructed):

        selection_prob = []
        current_R_idx = np.arange(X.shape[0])

        # The observed splits made using Y. We now split our reconstructed Y(r) and recompute the selection probabilities
        for split in self.selected_splits:
            
            # Computing raw scores for all the available splits of particular depth
            raw_scores = []
            for threshold, feature_idx, in split["all_splits"]:
                _, recon_y_left, X_right, recon_y_right, _, R_idx_right = _split(X, y_reconstructed, current_R_idx, feature_idx, threshold)
                G = _calculate_information_gain(y_reconstructed, recon_y_left, recon_y_right)
                raw_scores.append((1/self.tau) * G)

            # The chosen split and its corresponding raw score
            _, recon_y_left, X_right, recon_y_right, _, R_idx_right =  _split(X, y_reconstructed, current_R_idx, split["feature_index"], split["threshold"])
            G = _calculate_information_gain(y_reconstructed, recon_y_left, recon_y_right) 
            num =  (1/self.tau) * G
            
            # Likewise subtracting the max to prevent overflow for small tau values. The ratio should still be the same.
            raw_scores = np.array(raw_scores)
            max_score = np.max(raw_scores)
            
            num = np.exp(num - max_score)
            denom = np.sum(np.exp(raw_scores - max_score))

            # Save the selection probabilities
            selection_prob.append(num/denom)

            # Moving onto the right terminal region
            X = X_right
            y_reconstructed = recon_y_right
            current_R_idx = R_idx_right
         
        # Converting list to array
        selection_prob_array = np.array(selection_prob)

        # Use log to prevent underflow
        log_probs = np.log(selection_prob_array)

        # Cumulative sum
        cum_log_probs = np.cumsum(log_probs)

        # Revert back to true probability
        cum_probs = np.exp(cum_log_probs)
         
        return cum_probs


    # Computing cdf using the quad function 
    def quad_conditional_cdf(self, obs_r, m, R0, R1, P2Y, T):

        def integrand(r):
            y_reconstructed =  reconstruct_Y(r, R0, R1, P2Y, T, m)

            # Note this probability is an array. Hence, we need quad_vec function. NOT quad.
            probability = self.selection_prob(self.X, y_reconstructed)
            return f.pdf(r, 1, m-2) * probability

        num = quad_vec(integrand, 0, obs_r)[0]
        den = quad_vec(integrand, 0, np.inf)[0]

        return num / den

    # Computing cdf using the interpolation method
    def inter_conditional_cdf(self, obs_r, m, R0, R1, P2Y, T, grid_width=150, ngrid=10000, ncoarse=1000):

        grid = np.linspace(0.00001, grid_width, ngrid)       # dense grid
        eval_grid = np.linspace(0.00001, grid_width, ncoarse)  # coarse grid

        log_prior = f.logpdf(x=grid, dfn = 1, dfd = (m - 2))

        # 2D Matrix for since sel_probs has been modified into an array.
        # Replaced 'sel_probs = np.zeros(ncoarse)' with down below.
        num_depths = len(self.selected_splits)
        sel_probs_coarse = np.zeros((ncoarse, num_depths))

        for i, r in enumerate(eval_grid):
            y_reconstructed = reconstruct_Y(r, R0, R1, P2Y, T, m)
            prob_vec = self.selection_prob(self.X, y_reconstructed)
            sel_probs_coarse[i, :] = prob_vec

        interpolation = interp1d(eval_grid, sel_probs_coarse,
                            kind='linear',
                            axis = 0,
                            bounds_error=False,
                            fill_value='extrapolate')
        
        sel_probs_dense = interpolation(grid)

        log_post = log_prior[:, np.newaxis] + np.log(sel_probs_dense)

        # Exponentiate back to full probabilities        
        posterior = np.exp(log_post)

        denom = np.sum(posterior, axis=0)

        # Sum only the rows where 
        num = np.sum(posterior[grid <= obs_r, :], axis=0)

        return num / denom
    
    # Computing cdf using the interpolation method
    def inter_conditional_cdf(self, obs_r, m, R0, R1, P2Y, T, grid_width = 40, ngrid=5000, ncoarse=200):

        grid = np.linspace(0.00001, grid_width, ngrid)       # dense grid
        eval_grid = np.linspace(0.00001, grid_width, ncoarse)  # coarse grid

        log_prior = f.logpdf(x=grid, dfn = 1, dfd = (m - 2))

        # 2D Matrix for since sel_probs has been modified into an array.
        # Replaced 'sel_probs = np.zeros(ncoarse)' with down below.
        num_depths = len(self.selected_splits)
        sel_probs_coarse = np.zeros((ncoarse, num_depths))

        for i, r in enumerate(eval_grid):
            y_reconstructed = reconstruct_Y(r, R0, R1, P2Y, T, m)
            prob_vec = self.selection_prob(self.X, y_reconstructed)
            sel_probs_coarse[i, :] = prob_vec

        interpolation = interp1d(eval_grid, sel_probs_coarse,
                            kind='quadratic',
                            axis = 0,
                            bounds_error=False,
                            fill_value='extrapolate')
        
        sel_probs_dense = interpolation(grid)

        log_post = log_prior[:, np.newaxis] + np.log(sel_probs_dense)

        # Exponentiate back to full probabilities        
        posterior = np.exp(log_post)

        denom = np.sum(posterior, axis=0)

        # Sum only the rows where 
        num = np.sum(posterior[grid <= obs_r, :], axis=0)

        return num / denom