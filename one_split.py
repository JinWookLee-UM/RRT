import numpy as np
from scipy.interpolate import interp1d
from scipy.stats import multivariate_normal
from time import time
from scipy.stats import f
from scipy.integrate import quad
import matplotlib.pyplot as plt
import seaborn as sns





class ExpoTree:
    def __init__(self, min_samples_split=2, max_depth=float('inf'),
                 min_proportion=0.2, min_bucket=2, tau = 1):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.root = None
        self.min_proportion = min_proportion
        self.min_bucket = min_bucket
        self.terminal_nodes = []
        self.terminal_parents = []
        self.tau = tau

    def fit(self, X, y):
        # sd is std. dev. of randomization
        self.X = X
        self.y = y
        self.n = X.shape[0]
        self.root = self._build_tree(X, y)


        # print("Fit sd:", sd)

    def _build_tree(self, X, y, depth=0, membership=None,
                    prev_branch=None):
        selected_splits = []
        num_samples, num_features = X.shape
        
        # Split
        if num_samples >= max(self.min_samples_split, 2) and depth < self.max_depth:
            selected_split = self._select_split(X, y, num_features)
            selected_splits.append(selected_split)
            
  
        
            R1_idx = selected_split["R1_idx"]
            R2_idx = selected_split["R2_idx"]

        
            P0,P1,P2 = self.build_P0_P1_P2(n, R1_idx, R2_idx)
            m = self.compute_m(R1_idx, R2_idx)

            

            obs_r, T, R0, R1, P2Y = self.compute_comp(self.y, P0, P1, P2, m)


            #you split using the preselected split. (predetermined feature_index and threshold)
            #calculate information gain
            #exp(1/tau gain) = numerator
            #you add the rest of the unselected splits
            #denominator 
                
            
            F_val = self.conditional_cdf(obs_r, m, selected_split, R0, R1, P2Y, T)

            F_val2 = self.inter_conditional_cdf(obs_r, m, selected_split, R0, R1, P2Y, T)

            # F_val3 = self.inter_conditional_cdf2(obs_r, m, selected_split, R0, R1, P2Y, T)

            return [1-F_val,1-F_val2]


    def _select_split(self, X, y, num_features):
        selected_split = {}
        num_sample = X.shape[0]
        min_proportion = self.min_proportion
        idxs = []
        scores = []
        unselected_idxs = []
        # Override min_proportion if min_bucket is set
        if self.min_bucket is not None:
            start = self.min_bucket
            end = num_sample - self.min_bucket - 1
        else:
            start = int(np.floor(num_sample * min_proportion))
            end = num_sample - int(np.ceil(num_sample * min_proportion)) - 1
        # print(start, end)
        # print("Get best split sd:", sd_rand)
        # print(start, "start")
        # print(end, "end")
        # print(num_features, "num_features")

        # Evaluating over each split
        for feature_index in range(num_features):
            feature_values = X[:, feature_index]
            feature_values_sorted = feature_values.copy()
            feature_values_sorted.sort()
            # for i in range(len(feature_values_sorted) - 1):
            for i in range(start, end):
                threshold = feature_values_sorted[i]
                X_left, y_left, X_right, y_right, R1_idx, R2_idx = self._split(X, y, feature_index, threshold)
                if len(X_left) > 0 and len(X_right) > 0:
                    idx = (feature_index, i)
                    unselected_idx = (feature_index, threshold)
                    G_f_i = self._calculate_information_gain(y, y_left, y_right)
                    score = np.exp((1/self.tau) * G_f_i)
                    scores.append(score)

                    idxs.append(idx)
                    unselected_idxs.append(unselected_idx)
    
        
        scores_norm = scores/np.sum(scores)
        # print(scores_norm)

        index = range(len(idxs))
        selected_split_idx = np.random.choice(index,1,p=scores_norm)[0]

        feature_index = idxs[selected_split_idx][0]
        position = idxs[selected_split_idx][1]
        selected_split["feature_index"] = feature_index
        feature_values = X[:, feature_index]
        feature_values_sorted = feature_values.copy()
        feature_values_sorted.sort()
        threshold = feature_values_sorted[position]
        selected_split["threshold"] = threshold
        selected_split["position"] = position
        X_left, y_left, X_right, y_right, R1_idx, R2_idx = self._split(X, y, feature_index, threshold)
        selected_split["X_left"] = X_left
        selected_split["y_left"] = y_left
        selected_split["X_right"] = X_right
        selected_split["y_right"] = y_right
        selected_split["R1_idx"] = R1_idx
        selected_split["R2_idx"] = R2_idx
        unselected_idxs.remove((feature_index,threshold))
        selected_split["unselected"] = unselected_idxs
        # print(selected_split["unselected"])
        # print(feature_index,threshold)
        # print(selected_split)

        return selected_split
     

    def _split(self, X, y, feature_index, threshold):
        left_mask = X[:, feature_index] <= threshold
        right_mask = X[:, feature_index] > threshold
        return X[left_mask], y[left_mask], X[right_mask], y[right_mask], np.where(left_mask)[0], np.where(right_mask)[0]

    def _calculate_information_gain(self, y, y_left, y_right):
        var_total = np.var(y) * len(y)
        var_left = np.var(y_left) * len(y_left)
        var_right = np.var(y_right) * len(y_right)
        return (var_total - (var_left + var_right))/ np.sqrt(len(y))

    # R1_idx <- np.where(left_mask)[0]
    # R2_idx <- np.were(rigt_mask)[0]
    # You have Y, P0,P1,P2. Then, r_obs, then reconstructed y, then f density, probabilty locate idx

    def build_P0_P1_P2(self, n, R1_idx, R2_idx):
            
        nu_R = np.zeros((n, 1))
        nu_R[R1_idx] = 1.0/len(R1_idx)
        nu_R[R2_idx] = -1.0/len(R2_idx)
        
        #P0 matrix
        P0 = (nu_R @ nu_R.T) / (nu_R.T @ nu_R).item()
        
        e1 = np.zeros((n, 1))
        e1[R1_idx] = 1
        e2 = np.zeros((n, 1)) 
        e2[R2_idx] = 1
    
        IR1 = np.diagflat(e1)
        IR2 = np.diagflat(e2)
        
        #P1 matrix
        P1 = (IR1 - (e1 @ e1.T)/len(R1_idx)) + (IR2 - (e2 @ e2.T)/len(R2_idx))

        #P2 matrix
        P2 = np.eye(n) - P1 - P0
        return P0, P1, P2

    def compute_m(self, R1_idx, R2_idx):
        m = len(R1_idx) + len(R2_idx)
        return m

    def compute_comp(self, Y, P0, P1, P2, m):

        P0Y = P0 @ Y
        P1Y = P1 @ Y
        P2Y = P2 @ Y
        
        obs_r = (m - 2) * (np.linalg.norm(P0Y)**2) / (np.linalg.norm(P1Y)**2)
        
        # T, R0, R1
        T = np.linalg.norm(P0Y)**2 + np.linalg.norm(P1Y)**2

        R0 = P0Y / np.linalg.norm(P0Y) 
        R1 = P1Y / np.linalg.norm(P1Y)
        
        return obs_r, T, R0, R1, P2Y

    def reconstruct_Y(self, r, R0, R1, P2Y, T, m):
        y_reconstructed = (np.sqrt(r / (m - 2 + r)) * R0 + np.sqrt((m - 2) / (m - 2 + r)) * R1) * np.sqrt(T) + P2Y

        # return (np.sqrt(r / (m - 2 + r)) * R0 + np.sqrt((m - 2) / (m - 2 + r)) * R1) * np.sqrt(T) + P2Y
        return y_reconstructed

    def selection_prob(self, X, y_reconstructed, selected_split):
        X_left, recon_y_left, X_right, recon_y_right, R1_idx, R2_idx = self._split(X, y_reconstructed, 
                                                                                selected_split["feature_index"], selected_split["threshold"])
        G = self._calculate_information_gain(y_reconstructed, recon_y_left, recon_y_right) 
        num =  np.exp((1/self.tau) * G)
        denom = 0.0
        for feature_idx, threshold in selected_split["unselected"]:
            X_left, recon_y_left, X_right, recon_y_right, R1_idx, R2_idx = self._split(X, y_reconstructed, feature_idx, threshold)
            G = self._calculate_information_gain(y_reconstructed, recon_y_left, recon_y_right)
            denom += np.exp((1/self.tau) * G)
        

        return num/denom 
            
        

    def conditional_cdf(self, obs_r, m, selected_split, R0, R1, P2Y, T):

        f_density = lambda obs_r: f.pdf(obs_r, 1, m-2)

        
        def integrand(r):
            y_reconstructed =  self.reconstruct_Y(r, R0, R1, P2Y, T, m)
            probability = self.selection_prob(self.X, y_reconstructed, selected_split)
            return f_density(r) * probability


        num, _ = quad(integrand, 0, obs_r)
        den, _ = quad(integrand, 0, np.inf)

        return num / den
    

    def inter_conditional_cdf2(self, obs_r, m, selected_split, R0, R1, P2Y, T, grid_width = 15, ngrid=10000, ncoarse=50):

        f_density = lambda obs_r: f.pdf(obs_r, 1, m-2)

        r_grid = np.linspace(0.00001, grid_width, ngrid)       # dense grid (G0)
        eval_grid = np.linspace(0.00001, grid_width, ncoarse)  # coarse grid (G)

    
        coarse_values = np.zeros(ncoarse)
        for i, r in enumerate(eval_grid):
            y_reconstructed = self.reconstruct_Y(r, R0, R1, P2Y, T, m)
            sel_prob = self.selection_prob(self.X, y_reconstructed, selected_split)
            coarse_values[i] = f_density(r) * sel_prob


        interpolation = interp1d(eval_grid, coarse_values,
                            kind='quadratic',
                            bounds_error=False,
                            fill_value='extrapolate')
        integrand_dense = interpolation(r_grid)

        w = r_grid[1] - r_grid[0]
        den = np.sum(integrand_dense) * w
        num_range = r_grid <= obs_r
        num = np.sum(integrand_dense[num_range]) * w

        return num / den

    def inter_conditional_cdf(self, obs_r, m, selected_split, R0, R1, P2Y, T, grid_width = 25, ngrid=50000, ncoarse=200):

        grid = np.linspace(0.00001, grid_width, ngrid)       # dense grid (G0)
        eval_grid = np.linspace(0.00001, grid_width, ncoarse)  # coarse grid (G)

        log_prior = f.logpdf(x=grid, dfn = 1, dfd = (m - 2))

        sel_probs = np.zeros(ncoarse)

        for i, r in enumerate(eval_grid):
            y_reconstructed = self.reconstruct_Y(r, R0, R1, P2Y, T, m)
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

    def plot(self, results):
        
        quad_p = [x[0] for x in results]
        inter_p = [x[1] for x in results]

        #Empirical cdf
        plt.figure(figsize=(8, 5))
        sns.ecdfplot(quad_p, color="blue", label="quad based p-values")
        sns.ecdfplot(inter_p, color="orange", label="interpolation based p-values")
        plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)")
        plt.xlabel("P-value")
        plt.ylabel("ECDF")
        plt.title("Empirical CDF of P-values")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.show(block=False)

        # Q-Q Plot
        plt.figure(figsize=(8, 5))
        sorted_p_values = np.sort(quad_p)
        sorted_p_values_n = np.sort(inter_p)
        theoretical_quantiles = np.linspace(0, 1, len(results))

        plt.plot(theoretical_quantiles, sorted_p_values, marker='o', linestyle='', color="blue",
                label="quad based p-values")
        plt.plot(theoretical_quantiles, sorted_p_values_n, marker='o', linestyle='', color="orange", label="interpolation based p-values")
        plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)")
        plt.xlabel("Theoretical Uniform Quantiles")
        plt.ylabel("Empirical P-values")
        plt.title("Q-Q Plot: P-values vs. Uniform(0,1)")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.show()




        
        

if __name__ == "__main__":
    # Sample data
    # np.random.seed(42)

    
    # n, p = 50, 3
    # X = np.random.randint(-10, 10, size=(n, p))
    # y = np.random.randn(50)

    # # Create and train the regression tree
    # reg_tree = ExpoTree(min_samples_split=2, max_depth=2)
    # reg_tree.fit(X, y)
    # print(reg_tree.root)


    n = 50
    p = 3
    sigma = 1.0
    B = 100
    X = np.random.normal(size = (n,p))
    Y_list = [np.random.normal(loc= 0, scale = sigma, size = n) for _ in range(B)]
    results = []

    # Generate 100 datasets independently under the null, fit moddel and compute p-values. ecdf, qqplot to see if it is uniformly distributed. 
    
    for b, y in enumerate(Y_list):
        reg_tree = ExpoTree(min_samples_split=2, max_depth=2, tau = 0.2)
        reg_tree.fit(X, y)
        results.append(reg_tree.root)

    reg_tree.plot(results)

    # for b, y in enumerate(Y_list):
    #     reg_tree = ExpoTree(min_samples_split=2, max_depth=2, tau = 1)
    #     reg_tree.fit(X, y)
    #     results.append(reg_tree.root)

    # reg_tree.plot(results)

    # for b, y in enumerate(Y_list):
    #     reg_tree = ExpoTree(min_samples_split=2, max_depth=2, tau = 10)
    #     reg_tree.fit(X, y)
    #     results.append(reg_tree.root)

    # reg_tree.plot(results)

    # for b, y in enumerate(Y_list):
    #     reg_tree = ExpoTree(min_samples_split=2, max_depth=2, tau = 0.2)
    #     reg_tree.fit(X, y)
    #     results.append(reg_tree.root)

    # reg_tree.plot(results)

    ## Vary the two parameters, design different simulation settings
    ## naive method. just the f density. 
    ## Multiple steps. 