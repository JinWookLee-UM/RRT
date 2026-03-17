import numpy as np
from scipy.interpolate import interp1d
from scipy.stats import multivariate_normal
from time import time
from scipy.stats import f
from scipy.integrate import quad



class ExpoTree:
    def __init__(self, min_samples_split=2, max_depth=float('inf'),
                 min_proportion=0.2, min_bucket=2):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.root = None
        self.min_proportion = min_proportion
        self.min_bucket = min_bucket
        self.terminal_nodes = []
        self.terminal_parents = []
        self.p_values = []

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
        
        #First split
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
                
            
            F_val = self.conditional_cdf(obs_r, m, selected_splits, R0, R1, P2Y, T)

            p_value = 1 - F_val

            self.p_values.append(p_value)

            #Data in Right Child Node
            new_X = selected_split["X_right"]
            print(new_X)
            new_Y = selected_split["y_right"]
            num_samples, num_features = new_X.shape

            #Another split
            selected_split = self._select_split(new_X, new_Y, num_features)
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
                
            
            F_val = self.conditional_cdf(obs_r, m, selected_splits, R0, R1, P2Y, T)

            p_value = 1 - F_val

            self.p_values.append(p_value)

            print(self.p_values)

    def _select_split(self, X, y, num_features, tau = 1):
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
                    score = np.exp((1/tau) * G_f_i)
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

        return (np.sqrt(r / (m - 2 + r)) * R0 + np.sqrt((m - 2) / (m - 2 + r)) * R1) * np.sqrt(T) + P2Y

    def selection_prob(self, X, y_reconstructed, selected_splits, tau):
        probability = 1
        loop = 0

        for selected_split in selected_splits:
            if loop == 0:
                X_left, recon_y_left, X_right, recon_y_right, R1_idx, R2_idx = self._split(X, y_reconstructed, 
                                                                                        selected_split["feature_index"], selected_split["threshold"])
                G = self._calculate_information_gain(y_reconstructed, recon_y_left, recon_y_right) 
                num =  np.exp((1/tau) * G)
                denom = 0.0
                for feature_idx, threshold in selected_split["unselected"]:
                    X_left, recon_y_left, X_right, recon_y_right, R1_idx, R2_idx = self._split(X, y_reconstructed, feature_idx, threshold)
                    G = self._calculate_information_gain(y_reconstructed, recon_y_left, recon_y_right)
                    denom += np.exp((1/tau) * G)
                loop += 1
                probability *= num / denom
            else: 
                X_left, recon_y_right_left, X_right, recon_y_right_right, R1_idx, R2_idx = self._split(X_right, recon_y_right, 
                                                                                        selected_split["feature_index"], selected_split["threshold"])
                G = self._calculate_information_gain(recon_y_right, recon_y_right_left, recon_y_right_right) 
                num =  np.exp((1/tau) * G)
                denom = 0.0
                for feature_idx, threshold in selected_split["unselected"]:
                    X_left, recon_y_right_left, X_right, recon_y_right_right, R1_idx, R2_idx = self._split(X_right, recon_y_right, feature_idx, threshold)
                    G = self._calculate_information_gain(recon_y_right, recon_y_right_left, recon_y_right_right)
                    denom += np.exp((1/tau) * G)
                probability *= num / denom
        

        return probability
            
        

    def conditional_cdf(self, obs_r, m, selected_splits, R0, R1, P2Y, T):

        f_density = lambda obs_r: f.pdf(obs_r, 1, m-2)
        
        
        def num_integrand(r):
            y_reconstructed =  self.reconstruct_Y(r, R0, R1, P2Y, T, m)
            probability = self.selection_prob(self.X, y_reconstructed, selected_splits, tau = 1)
            return f_density(r) * probability

        def den_integrand(r):
            y_reconstructed =  self.reconstruct_Y(r, R0, R1, P2Y, T, m)
            probability = self.selection_prob(self.X, y_reconstructed, selected_splits, tau = 1)
            return f_density(r) * probability

        num, _ = quad(num_integrand, 0, obs_r)
        den, _ = quad(den_integrand, 0, np.inf)

        return num / den

if __name__ == "__main__":
    # Sample data
    np.random.seed(42)

    n, p = 100, 3
    X = np.random.randint(-10, 10, size=(n, p))
    y = np.random.randn(100)

    # Create and train the regression tree
    reg_tree = ExpoTree(min_samples_split=2, max_depth=2)
    reg_tree.fit(X, y)
