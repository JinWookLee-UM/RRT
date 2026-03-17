# Evaluating over each split
for feature_index in range(num_features):
    
    # 1. Sort X and y together by the feature
    # We need to know which y-value corresponds to which X-value
    sort_idx = np.argsort(X[:, feature_index])
    X_sorted = X[sort_idx, feature_index]
    y_sorted = y[sort_idx]
    
    # 2. Pre-calculate Totals (Start with everything on the Right)
    n_total = len(y)
    sum_total = np.sum(y)
    sum_sq_total = np.sum(y**2)
    
    # Initialize Left Bucket (Empty)
    n_left = 0
    sum_left = 0
    sum_sq_left = 0
    
    # Initialize Right Bucket (Full)
    n_right = n_total
    sum_right = sum_total
    sum_sq_right = sum_sq_total
    
    # Calculate Total Variance (SSE_Parent) once
    # SSE = Sum_Sq - (Sum^2 / N)
    sse_total = sum_sq_total - (sum_total**2 / n_total)

    # 3. Iterate through the sorted data (The "Scan")
    # We stop before the last element because Right bucket can't be empty
    for i in range(n_total - 1):
        
        # The value moving from Right -> Left
        y_val = y_sorted[i]
        threshold = X_sorted[i]
        
        # --- FAST UPDATE (O(1)) ---
        
        # Add to Left
        n_left += 1
        sum_left += y_val
        sum_sq_left += y_val**2
        
        # Remove from Right
        n_right -= 1
        sum_right -= y_val
        sum_sq_right -= y_val**2
        
        # --- CHECK CONSTRAINTS ---
        
        # Skip duplicate thresholds (handle ties)
        # If the next X is the same as current X, we haven't finished moving this "clump" yet.
        if i < n_total - 1 and X_sorted[i+1] == threshold:
            continue

        # Check min_bucket / min_proportion
        if self.min_bucket is not None:
            check = (n_left >= self.min_bucket) and (n_right >= self.min_bucket)
        else: 
            min_left  = int(np.floor(n_total * self.min_proportion))
            min_right = int(np.floor(n_total * self.min_proportion))
            check = (n_left >= min_left) and (n_right >= min_right)

        if not check:
            continue

        # --- CALCULATE GAIN ---
        
        # Calculate SSE for Left and Right using the sums we updated
        sse_left = sum_sq_left - (sum_left**2 / n_left)
        sse_right = sum_sq_right - (sum_right**2 / n_right)
        
        # Info Gain = SSE_Parent - (SSE_Left + SSE_Right)
        # Note: We divide by sqrt(N) to match your original formula
        gain = (sse_total - (sse_left + sse_right)) / np.sqrt(n_total)
        
        # Store the result
        idx = (threshold, feature_index)
        score = (1/self.tau) * gain
        scores.append(score)
        idxs.append(idx)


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


def selection_prob(self, X, y_reconstructed):
        
        log_selection_probs = []
        current_X = X
        current_R_idx = np.arange(X.shape[0])

        for split in self.selected_splits:
            
            # 1. FAST: Get all scores for this node in one pass
            raw_scores, possible_splits = self._compute_split_scores_fast(current_X, y_reconstructed)
            
            if not raw_scores:
                # If path is impossible, append -inf (log(0)) for this and all future steps
                # But to keep array shape consistent, we must handle this carefully.
                # For now, returning zeros for the rest of the path is safe.
                remaining_steps = len(self.selected_splits) - len(log_selection_probs)
                log_selection_probs.extend([-np.inf] * remaining_steps)
                break

            # 2. MATCH: Find the score of the split we actually took
            target_feat = split["feature_index"]
            target_thresh = split["threshold"]
            
            chosen_score = None
            
            # Iterate to find the matching split
            for score, (thresh, feat) in zip(raw_scores, possible_splits):
                if feat == target_feat and np.isclose(thresh, target_thresh):
                    chosen_score = score
                    break
            
            if chosen_score is None:
                # Path impossible
                remaining_steps = len(self.selected_splits) - len(log_selection_probs)
                log_selection_probs.extend([-np.inf] * remaining_steps)
                break

            # 3. STABLE MATH: Log-Sum-Exp
            log_denom = logsumexp(raw_scores)
            current_log_prob = chosen_score - log_denom
            
            log_selection_probs.append(current_log_prob)

            # Move down the tree
            _, recon_y_left, X_right, recon_y_right, _, R_idx_right =  _split(
                current_X, y_reconstructed, current_R_idx, 
                split["feature_index"], split["threshold"]
            )
            
            current_X = X_right
            y_reconstructed = recon_y_right
            current_R_idx = R_idx_right
            
        # --- RETURN LOGIC RESTORED ---
        
        # 1. Convert to array
        log_prob_array = np.array(log_selection_probs)
        
        # 2. Cumulative Sum in Log Space (equivalent to cumulative product in linear space)
        # [log(p1), log(p2)] -> [log(p1), log(p1)+log(p2)]
        cum_log_probs = np.cumsum(log_prob_array)
        
        # 3. Exponentiate to get back to probabilities [P1, P1*P2, ...]
        return np.exp(cum_log_probs)





##rrtree.py


import numpy as np
from scipy.interpolate import interp1d
from scipy.stats import f
from scipy.integrate import quad_vec
from scipy.special import logsumexp
import time
from utils import reconstruct_Y
from utils import build_P0_P1_P2, compute_m, compute_comp, naive_conditional_cdf
from utils import _split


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


    def _compute_split_scores_fast(self, X, y):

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

        raw_scores, possible_splits = self._compute_split_scores_fast(X, y)      
                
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
            raw_scores, possible_splits = self._compute_split_scores_fast(current_X, y_reconstructed)

            # Initialize the selection score            
            chosen_score = None
            
            # Locate the split and compute the selection probability 
            for score, (threshold, feature) in zip(raw_scores, possible_splits):
                if feature == split["feature_index"] and np.isclose(threshold, split["threshold"]):
                    chosen_score = score
                    break
            
            # Use log to simply calculate scores as raw values. Get rid of exp. 
            log_denom = logsumexp(raw_scores)
            current_log_prob = chosen_score - log_denom
            
            log_selection_probs.append(current_log_prob)

            # Continue the split
            _, _, X_right, recon_y_right, _, R_idx_right =  _split(current_X, y_reconstructed, current_R_idx, split["feature_index"], split["threshold"])
            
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

            # Note this probability is an array. Hence, we need quad_vec function. NOT quad.
            probability = self.selection_prob(self.X, y_reconstructed)
            return f.pdf(r, 1, m-2) * probability

        num = quad_vec(integrand, 0, obs_r)[0]
        den = quad_vec(integrand, 0, np.inf)[0]

        return num / den

    
    # Computing cdf using the interpolation method
    def inter_conditional_cdf(self, obs_r, m, R0, R1, P2Y, T, grid_width = 100, ngrid=5000, ncoarse=1000):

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