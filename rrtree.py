import numpy as np
from scipy.interpolate import interp1d
from scipy.stats import f
from scipy.integrate import quad
from scipy.special import logsumexp
import time
from utils import reconstruct_Y
from utils import build_P0_P1_P2, compute_m, compute_comp, naive_conditional_cdf
from utils import _split

# %%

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

        while current_X.shape[0] >= max(self.min_samples_split, 2) and depth < self.max_depth:
            result = self._select_split(current_X, current_y, R_idx)

            # Branching will stop if split is invalid according to condition in _select_split
            if result is None: 
                break
            
            current_X, current_y, R_idx = result
            split_occurred = True
            depth = depth + 1


        final_split = self.selected_splits[-1]

        # The final left child node is our terminal region of interest
        R1_idx = final_split["R1_idx"]
        R2_idx = final_split["R2_idx"] 

        # Compute all components for pivot and test statistic
        P0,P1,P2 = build_P0_P1_P2(self.n, R1_idx, R2_idx)
        m = compute_m(R1_idx, R2_idx)
        obs_r, T, R0, R1, P2Y = compute_comp(self.y, P0, P1, P2, m)              
        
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


    def _compute_split_scores(self, X, y):

        n_total = len(y)
        sum_total = np.sum(y)
        sum_sq_total = np.sum(y**2)
        sse_total = sum_sq_total - (sum_total**2 / n_total)
        
        raw_scores = []
        possible_splits = []

        # Loop through each feature
        for feature_index in range(X.shape[1]):
            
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
                
                # Deciding the split index (Assessing from index: start to index: end)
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
                score = (1/self.tau) * gain
                
                raw_scores.append(score)
                possible_splits.append((threshold, feature_index))
                
        return raw_scores, possible_splits
    
    
    def _select_split(self, X, y, R_idx):
              
        selected_split = {}

        raw_scores, possible_splits = self._compute_split_scores(X, y)      
                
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
        selected_split["feature_index"] = feature_index

        #Assigning selected threshold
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
        selected_split["all_splits"] = possible_splits

        self.selected_splits.append(selected_split)

        # Continue to split on the leaf on the right
        return X_right, y_right, R2_idx
        


    def selection_prob(self, X, y_reconstructed):
        
        log_selection_probs = []
        current_X = X
        current_R_idx = np.arange(X.shape[0])

        for split in self.selected_splits:
            
            # Recalculate all scores and possible splits based on reconstructed Y
            raw_scores, possible_splits = self._compute_split_scores(current_X, y_reconstructed)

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
            _, _, X_right, recon_y_right, _, R_idx_right =  _split(current_X, y_reconstructed, current_R_idx, split["feature_index"], split["threshold"])
            
            # The new parent region
            current_X = X_right
            y_reconstructed = recon_y_right
            current_R_idx = R_idx_right
                    
        # Converting to array for cumsum
        log_prob_array = np.array(log_selection_probs)
        
        # Cumulative sum to compute probabilities across each depth
        cum_log_probs = np.cumsum(log_prob_array)
        
        # Exponentiate to real probabilities
        return np.exp(cum_log_probs)
    
    # Computing cdf using the quad function 
    def quad_conditional_cdf(self, obs_r, m, R0, R1, P2Y, T):

        def integrand(r):
            y_reconstructed =  reconstruct_Y(r, R0, R1, P2Y, T, m)

            # Note I want the final probability: the cumsum of all probabilities. Quad_vec takes an array, but no equivalent argument for points
            probability = self.selection_prob(self.X, y_reconstructed)[-1]
            return f.pdf(r, 1, m-2) * probability

        num = quad(integrand, 0, obs_r, points = [0])[0]

        # Separate denominator. Best to let quad compute the singularity and asymptotic tail separately.
        den_1 = quad(integrand, 0, 1, points=[0])[0]
        den_2 = quad(integrand, 1, np.inf)[0]
        den = den_1 + den_2

        return num / den

    # Computing cdf using the interpolation method
    def inter_conditional_cdf(self, obs_r, m, R0, R1, P2Y, T, grid_width=150, ngrid=10000, ncoarse=1000):

        # Using a squared grid to assign more points near zero and less to the right. The density goes to infinity at zero
        sqrt_grid = np.linspace(np.sqrt(0.00001), np.sqrt(grid_width), ngrid)
        grid = sqrt_grid ** 2  
        
        # linear coarse grid
        eval_grid = np.linspace(0.00001, grid_width, ncoarse)

        # squared coarse grid
        # sqrt_eval = np.linspace(np.sqrt(0.00001), np.sqrt(grid_width), ncoarse)
        # eval_grid = sqrt_eval ** 2
        
        # F-density pre-correction
        f_den = f.logpdf(x=grid, dfn = 1, dfd = (m - 2))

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

        corrected_prob = f_den[:, np.newaxis] + np.log(sel_probs_dense)      
        final_prob = np.exp(corrected_prob)

        # Instead of rectangles, use trapezoid to approximate area under the curve.
        denom = np.trapezoid(final_prob, grid, axis=0)

        # Calculating numerator. 
        # If/else here is a safety check in case there is less than two points below obs_r. You need at least two points to compute area of trapezoid!
        if np.sum(grid <= obs_r) < 2: # If there is actually one or zero point here, area = 0.
            num = 0.0 
        else:  # Otherwise, calculate area from 0 to observed r
            num = np.trapezoid(final_prob[grid <= obs_r, :], grid[grid <= obs_r], axis=0)

        return num / denom