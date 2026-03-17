import numpy as np
from scipy.interpolate import interp1d
from scipy.stats import multivariate_normal
from time import time
from scipy.stats import f
from scipy.integrate import quad
import matplotlib.pyplot as plt
import seaborn as sns
import time
from tqdm import tqdm
import pickle

def _split(X, y, feature_index, threshold):
    
    left_reg = X[:, feature_index] <= threshold
    right_reg = X[:, feature_index] > threshold

    return X[left_reg], y[left_reg], X[right_reg], y[right_reg], np.where(left_reg)[0], np.where(right_reg)[0]


def _calculate_information_gain(y, y_left, y_right):
    
    var_total = np.var(y) * len(y)
    var_left = np.var(y_left) * len(y_left)
    var_right = np.var(y_right) * len(y_right)

    return (var_total - (var_left + var_right))/ np.sqrt(len(y))

def build_P0_P1_P2(n, R1_idx, R2_idx):

    #P0 matrix
    nu_R = np.zeros((n, 1))
    nu_R[R1_idx] = 1.0/len(R1_idx)
    nu_R[R2_idx] = -1.0/len(R2_idx)
    P0 = (nu_R @ nu_R.T) / (nu_R.T @ nu_R).item()

    #P1 matrix
    e1 = np.zeros((n, 1))
    e1[R1_idx] = 1
    e2 = np.zeros((n, 1)) 
    e2[R2_idx] = 1
    P1 = (np.diagflat(e1) - (e1 @ e1.T)/len(R1_idx)) + (np.diagflat(e2) - (e2 @ e2.T)/len(R2_idx))

    #P2 matrix
    P2 = np.eye(n) - P1 - P0
    
    return P0, P1, P2

def compute_m(R1_idx, R2_idx):
    
    m = len(R1_idx) + len(R2_idx)

    return m 

def compute_comp(Y, P0, P1, P2, m):

    P2Y = P2 @ Y
    
    obs_r = (m - 2) * (np.linalg.norm(P0@Y)**2) / (np.linalg.norm(P1@Y)**2)
    
    T = np.linalg.norm(P0@Y)**2 + np.linalg.norm(P1@Y)**2

    R0 = P0@Y / np.linalg.norm(P0@Y) 
    R1 = P1@Y / np.linalg.norm(P1@Y)
    
    return obs_r, T, R0, R1, P2Y  

def reconstruct_Y(r, R0, R1, P2Y, T, m):
    y_reconstructed = (np.sqrt(r / (m - 2 + r)) * R0 + np.sqrt((m - 2) / (m - 2 + r)) * R1) * np.sqrt(T) + P2Y

    return y_reconstructed

def naive_conditional_cdf(obs_r, m):

    return f.cdf(obs_r, dfn=1, dfd=m-2)


def plot(results, sigma):

        # (Task) Need to account for cases where the tree does not split at all.
        
    quad_p = [x[0] for x in results]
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
    plt.title(f"Empirical CDF of P-values-- sigma{sigma}")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(f"Empirical CDF of P-values-- sigma{sigma}.png", dpi=300, bbox_inches="tight")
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
    plt.title(f"Q-Q Plot: P-values-- sigma{sigma}")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(f"Q-Q Plot: P-values-- sigma{sigma}.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_time_comparison(results, sigma):
    clean_results = [x for x in results if x is not None and len(x) == 5]
    
    time_quad = np.array([x[3] for x in clean_results])
    time_inter = np.array([x[4] for x in clean_results])
    
    plt.figure(figsize=(7, 7))

    plt.scatter(time_quad, time_inter, color='purple', alpha=0.5, s=10)

    # Drawing the diagonal line. We expect the points to fall below this line since quad takes longer.
    min_val = min(np.min(time_quad), np.min(time_inter))
    max_val = max(np.max(time_quad), np.max(time_inter))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    
    plt.xlabel("Quad Time (seconds)")
    plt.ylabel("Interpolation Time (seconds)")
    plt.title(f"Execution time comparison (Sigma={sigma})")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3, which="both") 

    plt.tight_layout()
    plt.savefig(f"Execution time comparison_sigma{sigma}.png", dpi=300)
    plt.close()


def plot_histo_diff(results, sigma):

    clean_results = [x for x in results if x is not None and len(x) == 5]

    quad_p = np.array([x[3] for x in clean_results])
    inter_p = np.array([x[4] for x in clean_results])
    
    differences = quad_p - inter_p

    plt.figure(figsize=(8, 5))
    sns.histplot(differences, bins=50, color="purple", alpha=0.6)

    plt.title(f"P-value Difference (Quad - Interp) for Sigma={sigma}")
    plt.xlabel("P-value Difference")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"P-Diff_Hist_sigma{sigma}.png", dpi=300)
    plt.close()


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
        
        num_samples, num_features = X.shape
        self.X = X
        self.y = y

        while num_samples >= max(self.min_samples_split, 2) and depth <= self.max_depth:
            selected_split = self._select_split(self.X, self.y, num_features)

            # Branching will stop if no more splits can be made according to condition in _select_split
            if selected_split is None:
                break
        
            R1_idx = selected_split["R1_idx"]
            R2_idx = selected_split["R2_idx"]
            P0,P1,P2 = build_P0_P1_P2(self.n, R1_idx, R2_idx)
            m = compute_m(R1_idx, R2_idx)
            obs_r, T, R0, R1, P2Y = compute_comp(self.y, P0, P1, P2, m)              

            # Improvement: Currently computes cdf for right-most terminal region. 
            # Modify to record all p-values for every split made by tree.
            
            start_q = time.perf_counter()
            F_val_quad = self.conditional_cdf(obs_r, m, selected_split, R0, R1, P2Y, T)
            end_q = time.perf_counter()
            time_quad = end_q - start_q

            start_i = time.perf_counter()
            F_val_inter = self.inter_conditional_cdf(obs_r, m, selected_split, R0, R1, P2Y, T)
            end_i = time.perf_counter()
            time_inter = end_i - start_i
            
            F_val_naive = naive_conditional_cdf(obs_r, m)

            depth = depth + 1

            # Continue to split on the leaf on the right
            self.X = selected_split["X_right"] 
            self.y = selected_split["y_right"]
            self.n = self.X.shape[0]
            num_samples, num_features = self.X.shape

        return [1-F_val_quad, 1-F_val_inter, 1-F_val_naive, time_quad, time_inter]

    
    def _select_split(self, X, y, num_features):
        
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
                score = np.exp((1/self.tau) * G_f_i)
                scores.append(score)
                idxs.append(idx)

        # This will lead to ending _build_tree
        if len(scores) == 0:
            return None
            
        scores_norm = scores/np.sum(scores)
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
        
        X_left, recon_y_left, X_right, recon_y_right, R1_idx, R2_idx = _split(X, y_reconstructed, selected_split["feature_index"], selected_split["threshold"])
        G = _calculate_information_gain(y_reconstructed, recon_y_left, recon_y_right) 
        num =  np.exp((1/self.tau) * G)
        denom = 0.0
        
        for threshold, feature_idx, in selected_split["all_splits"]:
            X_left, recon_y_left, X_right, recon_y_right, R1_idx, R2_idx = _split(X, y_reconstructed, feature_idx, threshold)
            G = _calculate_information_gain(y_reconstructed, recon_y_left, recon_y_right)
            denom += np.exp((1/self.tau) * G)
        
        return num/denom 

    
    def conditional_cdf(self, obs_r, m, selected_split, R0, R1, P2Y, T):

        def integrand(r):
            y_reconstructed =  reconstruct_Y(r, R0, R1, P2Y, T, m)
            probability = self.selection_prob(self.X, y_reconstructed, selected_split)
            return f.pdf(r, 1, m-2) * probability

        num = quad(integrand, 0, obs_r)[0]
        den = quad(integrand, 0, np.inf)[0]

        return num / den

    
    def inter_conditional_cdf(self, obs_r, m, selected_split, R0, R1, P2Y, T, grid_width = 25, ngrid=5000, ncoarse=50):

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

def _model_tree(n, p, sigma):
    
    simulation_results = []  

    X = np.random.normal(loc=0, scale = 1, size = (n,p))

    print(f"Running Sigma={sigma}")
    for i in tqdm(range(1000)):
        y = np.random.normal(loc=0, scale=sigma, size=n)
        
        model = RRTree(
            min_bucket = 5,
            min_proportion=0.2,
            tau=1
        )
        
        model.fit(X, y)
        
        if model.root is not None:
            simulation_results.append(model.root)

    filename = f"results_sigma_{sigma}.pkl"
    with open(filename, "wb") as f:
        pickle.dump(simulation_results, f)
    print(f"Saved simulation data to {filename}")
            
    plot(simulation_results, sigma)
    plot_time_comparison(simulation_results, sigma)
    plot_histo_diff(simulation_results, sigma)




        
        


    # Sample data
    # np.random.seed(42)

    
    # n, p = 50, 3
    # X = np.random.randint(-10, 10, size=(n, p))
    # y = np.random.randn(50)

    # # Create and train the regression tree
    # reg_tree = ExpoTree(max_depth=2)
    # reg_tree.fit(X, y)
    # print(reg_tree.root)

if __name__ == "__main__":
    
    n = 50
    p = 5
    sigma_levels = [0.1,1,10]
    
    for sigma in sigma_levels:
        _model_tree(n, p, sigma)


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

    


    

    #Varying noise scales

    # noise_levels = [5, 10, 1, 2]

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

    # #Varying dimensions:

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



