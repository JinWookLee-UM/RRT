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
        self.X = X
        self.y = y

        # Multiple Splits
        while num_samples >= max(self.min_samples_split, 2) and depth <= self.max_depth:
            selected_split = self._select_split(self.X, self.y, num_features)
            if selected_split is None:
                break
            if selected_split["X_right"].shape[0] == 0:
                break
            selected_splits.append(selected_split)
        
            R1_idx = selected_split["R1_idx"]
            R2_idx = selected_split["R2_idx"]

        
            P0,P1,P2 = self.build_P0_P1_P2(self.n, R1_idx, R2_idx)
            m = self.compute_m(R1_idx, R2_idx)

            

            obs_r, T, R0, R1, P2Y = self.compute_comp(self.y, P0, P1, P2, m)


            #you split using the preselected split. (predetermined feature_index and threshold)
            #calculate information gain
            #exp(1/tau gain) = numerator
            #you add the rest of the unselected splits
            #denominator 
                
            
            #F_val = self.conditional_cdf(obs_r, m, selected_split, R0, R1, P2Y, T)

            F_val2 = self.inter_conditional_cdf(obs_r, m, selected_split, R0, R1, P2Y, T)

            F_val3 = self.naive_conditional_cdf(obs_r, m)

            # F_val3 = self.inter_conditional_cdf2(obs_r, m, selected_split, R0, R1, P2Y, T)

            depth = depth + 1

            self.X = selected_split["X_right"] 
            self.y = selected_split["y_right"]
            self.n = self.X.shape[0]
            num_samples, num_features = self.X.shape

            # print(selected_split["threshold"], selected_split["feature_index"])

        return [1-F_val2, 1-F_val3]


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
    
        if len(scores) == 0:
            return None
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
        # Build list of all candidate splits: selected + unselected
        all_candidates = [(selected_split["feature_index"], selected_split["threshold"])] \
                        + selected_split["unselected"]

        gains = []
        for feature_idx, threshold in all_candidates:
            X_left, recon_y_left, X_right, recon_y_right, R1_idx, R2_idx = \
                self._split(X, y_reconstructed, feature_idx, threshold)
            # If split is degenerate, give very low gain
            if len(recon_y_left) == 0 or len(recon_y_right) == 0:
                gains.append(-1e6)
                continue
            G = self._calculate_information_gain(y_reconstructed, recon_y_left, recon_y_right)
            gains.append(G / self.tau)

        gains = np.array(gains, dtype=float)

        # log-sum-exp stabilization
        max_g = np.max(gains)
        stable = np.exp(np.clip(gains - max_g, -50, 50))
        Z = np.sum(stable)

        if not np.isfinite(Z) or Z <= 0:
            # fall back to uniform if everything blew up
            return 1.0 / len(all_candidates)

        probs = stable / Z

        # probability of the originally selected split is the first element
        return probs[0]

            
        

    def conditional_cdf(self, obs_r, m, selected_split, R0, R1, P2Y, T):

        f_density = lambda obs_r: f.pdf(obs_r, 1, m-2)

        
        def integrand(r):
            y_reconstructed =  self.reconstruct_Y(r, R0, R1, P2Y, T, m)
            probability = self.selection_prob(self.X, y_reconstructed, selected_split)
            return f_density(r) * probability


        num, _ = quad(integrand, 0, obs_r)
        den, _ = quad(integrand, 0, np.inf)

        return num / den
    

    def naive_conditional_cdf(self, obs_r, m):

        return f.cdf(obs_r, dfn=1, dfd=m-2)

    # grid_width = 25, ngrid=50000, ncoarse=200
    def inter_conditional_cdf(self, obs_r, m, selected_split, R0, R1, P2Y, T, grid_width = 10, ngrid=5000, ncoarse=50):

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

        
        sel_probs = np.where(np.isfinite(sel_probs), sel_probs, 0.0)
        sel_probs = np.clip(sel_probs, 1e-12, 1.0)

        log_post = log_prior + np.log(sel_probs)

        log_post -= np.max(log_post)
        posterior = np.exp(log_post)


        sum = 0
        num = 0
        for g in range(ngrid):
            sum += posterior[g]
            if grid[g] <= obs_r:
                num += posterior[g]
        return num/sum

    def plot(self, results):
        
        inter_p = [x[1] for x in results]
        naive_p = [x[2] for x in results]

        #Empirical cdf
        plt.figure(figsize=(8, 5))
        sns.ecdfplot(quad_p, color="blue", label="quad based p-values")
        sns.ecdfplot(inter_p, color="orange", label="interpolation based p-values")
        sns.ecdfplot(naive_p, color="green", label="naive p-values")
        plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)")
        plt.xlabel("P-value")
        plt.ylabel("ECDF")
        plt.title("Empirical CDF of P-values")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(f"ecdf_plot_depth_{self.max_depth}_tau_{self.tau}.png", dpi=300, bbox_inches="tight")
        plt.close()


        # Q-Q Plot
        plt.figure(figsize=(8, 5))
        sorted_p_values_quad = np.sort(quad_p)
        sorted_p_values_inter = np.sort(inter_p)
        sorted_p_values_naive = np.sort(naive_p)
        theoretical_quantiles = np.linspace(0, 1, len(results))

        plt.plot(theoretical_quantiles, sorted_p_values_quad, marker = ".", linestyle='', color="blue",
                label="quad based p-values")
        plt.plot(theoretical_quantiles, sorted_p_values_inter, marker = ".", linestyle='', color="orange", label="interpolation based p-values")
        plt.plot(theoretical_quantiles, sorted_p_values_naive, marker = ".", linestyle='', color="green", label="naive based p-values")
        plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)")
        plt.xlabel("Theoretical Uniform Quantiles")
        plt.ylabel("Empirical P-values")
        plt.title("Q-Q Plot: P-values vs. Uniform(0,1)")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(f"qq_plot_depth_{self.max_depth}_tau_{self.tau}.png", dpi=300, bbox_inches="tight")
        plt.close()



    def plot2(self, results, tag = ""):
        
        inter_p = [x[0] for x in results]
        naive_p = [x[1] for x in results]

        #Empirical cdf
        plt.figure(figsize=(8, 5))
        sns.ecdfplot(inter_p, color="orange", label="interpolation based p-values")
        sns.ecdfplot(naive_p, color="green", label="naive p-values")
        plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)")
        plt.xlabel("P-value")
        plt.ylabel("ECDF")
        plt.title(f"Empirical CDF of P-values {tag}")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(f"ecdf_plot {tag}.png", dpi=300, bbox_inches="tight")
        plt.close()


        # Q-Q Plot
        plt.figure(figsize=(8, 5))
        sorted_p_values_inter = np.sort(inter_p)
        sorted_p_values_naive = np.sort(naive_p)
        theoretical_quantiles = np.linspace(0, 1, len(results))
        plt.plot(theoretical_quantiles, sorted_p_values_inter, marker = ".", linestyle='', color="orange", label="interpolation based p-values")
        plt.plot(theoretical_quantiles, sorted_p_values_naive, marker = ".", linestyle='', color="green", label="naive based p-values")
        plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Expected (Uniform)")
        plt.xlabel("Theoretical Uniform Quantiles")
        plt.ylabel("Empirical P-values")
        plt.title(f"QQ Plot {tag}")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(f"qq_plot {tag}.png", dpi=300, bbox_inches="tight")
        plt.close()

    

        
        

if __name__ == "__main__":
    # Sample data
    # np.random.seed(42)

    
    # n, p = 50, 3
    # X = np.random.randint(-10, 10, size=(n, p))
    # y = np.random.randn(50)

    # # Create and train the regression tree
    # reg_tree = ExpoTree(max_depth=2)
    # reg_tree.fit(X, y)
    # print(reg_tree.root)


    n = 50
    p = 3
    sigma = 1.0
    B = 1000
    X = np.random.normal(size = (n,p))
    Y_list = [np.random.normal(loc= 0, scale = sigma, size = n) for _ in range(B)]
    results = []

    # Generate 100 datasets independently under the null, fit moddel and compute p-values. ecdf, qqplot to see if it is uniformly distributed. 
    
    # for b, y in enumerate(Y_list):
    #     reg_tree = ExpoTree(max_depth=2, tau = 0.5)
    #     reg_tree.fit(X, y)
    #     results.append(reg_tree.root)

    # reg_tree.plot(results)

    # for b, y in enumerate(Y_list):
    #     reg_tree = ExpoTree(max_depth=2, tau = 1)
    #     reg_tree.fit(X, y)
    #     results.append(reg_tree.root)

    # reg_tree.plot(results)

    # for b, y in enumerate(Y_list):
    #     reg_tree = ExpoTree(max_depth=2, tau = 2)
    #     reg_tree.fit(X, y)
    #     results.append(reg_tree.root)

    # reg_tree.plot(results)

    # for b, y in enumerate(Y_list):
    #     reg_tree = ExpoTree(max_depth=2, tau = 1)
    #     reg_tree.fit(X, y)
    #     results.append(reg_tree.root)

    # reg_tree.plot2(results)

    def simulate_data(n=200, p=10, a=1, b=2, noise_dist="normal", noise_scale=1.0, seed=None):
        
        if seed is not None:
            np.random.seed(seed)


        X = np.random.normal(0, 1, size=(n, p))


        cond1 = (X[:, 0] <= 0).astype(float)       # 1_(x1 <= 0)
        cond2 = (X[:, 1] > 0).astype(float)        # 1_(x2 > 0)
        cond3 = ((X[:, 2] * X[:, 1]) > 0).astype(float)  # 1_(x3 * x2 > 0)

        mu = b * cond1 * (1 + a * cond2 + cond3)
        eps = np.random.normal(0, noise_scale, size=n)

        Y = mu + eps

        #Varying noise scale: (noise scale: 1,2 5, 10)
        #Varying dimensions: (5, 10, 15)

        return X, Y
    

    def simulate_data2(n=500, eta=0.5, seed=None):
        

        if seed is not None:
            np.random.seed(seed)

        X = np.random.normal(0, 1, size=(n, 10))

        mu = np.sum(X[:, :5], axis=1)   


        Y = np.random.lognormal(mean=mu, sigma=eta, size=n)

        A = np.random.normal(loc=Y, scale=np.sqrt(0.1), size=n)

        return X, Y, A
    

    import numpy as np
    from scipy.stats import norm
    

    def simulate_bcf_data(
        n=500,
        treatment_effect_type="heterogeneous",   # "homogeneous" or "heterogeneous"
        mu_type="linear",                        # "linear" or "nonlinear"
        seed=None
    ):
        if seed is not None:
            np.random.seed(seed)


        X = np.zeros((n, 5))
        X[:, 0:3] = np.random.normal(0, 1, size=(n, 3))        
        X[:, 3] = np.random.binomial(1, 0.5, size=n)       
        X[:, 4] = np.random.choice([1, 2, 3], size=n)    

        
        if treatment_effect_type == "homogeneous":
            tau = 3 * np.ones(n)
        elif treatment_effect_type == "heterogeneous":
            tau = 1 + 2 * X[:, 1] * X[:, 4]   
        else:
            raise ValueError("treatment_effect_type must be 'homogeneous' or 'heterogeneous'")

       
        g = {1: 2, 2: -1, 3: -4} 
        gvals = np.array([g[int(x5)] for x5 in X[:, 4]])

        if mu_type == "linear":
            mu = 1 + gvals + X[:, 0] * X[:, 2]
        elif mu_type == "nonlinear":
            mu = -6 + gvals + 6 * np.abs(X[:, 2] - 1)
        else:
            raise ValueError("mu_type must be 'linear' or 'nonlinear'")

        
        s = np.std(mu)
        u = np.random.uniform(0, 1, size=n)

        pi = 0.8 * norm.cdf((3 * mu) / s - 0.5 * X[:, 0]) + 0.05 + u / 10
        pi = np.clip(pi, 0.01, 0.99)  

        
        W = np.random.binomial(1, pi)

        
        eps = np.random.normal(0, 1, size=n)
        Y = mu + tau * W + eps

        return X, Y

    treatments = ["homogeneous", "heterogeneous"]
    mu_types = ["linear", "nonlinear"]
    sample_size = [250,500]

    for treatment in treatments:
        
        for mu in mu_types:
            simulation_results = []
            for r in range(500):
                X, y = simulate_bcf_data(treatment_effect_type=treatment, mu_type = mu)
                model = ExpoTree(
                min_samples_split=50,
                max_depth=3,
                min_bucket=20,
                min_proportion=0.2,
                tau=1
                )
                model.fit(X, y)
                simulation_results.append(model.root)

 
            model.plot2(simulation_results, tag=f"_treatment{treatment}_mu_type{mu}")



    # eta_levels = [0.01, 0.5, 1, 2]
    # sample_size = [100, 500, 1000]

    # for eta in eta_levels:
    #     simulation_results = []

    #     for r in range(1000):
    #         X, y, A = simulate_data2(eta = eta)
    #         model = ExpoTree(
    #             min_samples_split=50,
    #             max_depth=3,
    #             min_bucket=20,
    #             min_proportion=0.2,
    #             tau=1
    #         )
    #         model.fit(X, A)
    #         simulation_results.append(model.root)

    #     # Add noise-level tag to filename
    #     model.plot2(simulation_results, tag=f"_eta{eta}")

    # for n in sample_size:
    #     simulation_results = []

    #     for r in range(1000):
    #         X, y, A = simulate_data2(n = n)
    #         model = ExpoTree(
    #             min_samples_split=50,
    #             max_depth=3,
    #             min_bucket=20,
    #             min_proportion=0.2,
    #             tau=1
    #         )
    #         model.fit(X, A)
    #         simulation_results.append(model.root)

    #     # Add noise-level tag to filename
    #     model.plot2(simulation_results, tag=f"_samplesize{n}")

    


    

    # #Varying noise scales

    # noise_levels = [1.0, 2, 5, 10]

    # for noise in noise_levels:

    #     simulation_results = []  

    #     for r in range(1000):
    #         X, y = simulate_data(noise_scale=noise)
    #         model = ExpoTree(
    #             min_samples_split=50,
    #             max_depth=3,
    #             min_bucket=20,
    #             min_proportion=0.2,
    #             tau=1
    #         )
    #         model.fit(X, y)
    #         simulation_results.append(model.root)

    #     # Add noise-level tag to filename
    #     model.plot2(simulation_results, tag=f"_noise{noise}")

    # # #Varying dimensions:

    # p_levels = [5, 10, 20]

    # for p_level in p_levels:

    #     simulation_results = []  

    #     for r in range(1000):
    #         X, y = simulate_data(p = p_level)
    #         model = ExpoTree(
    #             min_samples_split=50,
    #             max_depth=3,
    #             min_bucket=20,
    #             min_proportion=0.2,
    #             tau=1
    #         )
    #         model.fit(X, y)
    #         simulation_results.append(model.root)

    #     # Add noise-level tag to filename
    #     model.plot2(simulation_results, tag=f"_p{p_level}")





    

    ## Vary the two parameters, design different simulation settings
    ## naive method. just the f density. 
    ## Multiple steps. 

    # Compare runtime between quad and interpolation
    # 1000 simulations
    # Simulations section. Different kinds of settings
