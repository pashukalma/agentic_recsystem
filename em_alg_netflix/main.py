import numpy as np
import common
import em
import time

def main():
    # Load the dataset
    print("Loading Netflix incomplete dataset...")
    X = np.loadtxt("netflix/netflix_incomplete.txt")
    n, d = X.shape
    print(f"Dataset shape: {n} users by {d} movies.\n")

    K = 12
    best_log_lh = -np.inf
    best_mixture = None
    best_seed = -1

    # Evaluate seeds to find the optimal mixture model
    for seed in [0, 1, 2, 3, 4]:
        print(f"--- Running EM with Seed {seed} for K = {K} ---")
        t_start = time.perf_counter()
        mixture, post = common.init(X, K, seed)
        mixture_fit, post_fit, log_lh = em.run(X, mixture, post)
        t_end = time.perf_counter()
        print(f"Seed {seed} | Final Log-Likelihood: {log_lh:.4f} | Time: {t_end - t_start:.2f}s")
        
        if log_lh > best_log_lh:
            best_log_lh = log_lh
            best_mixture = mixture_fit
            best_seed = seed

    print(f"\nOptimal run achieved on Seed {best_seed} with Log-Likelihood: {best_log_lh:.4f}")
    
    # Reconstruct matrix
    print("Filling missing coordinates with expectation values...")
    X_completed = em.fill_matrix(X, best_mixture)
    print("Completed matrix subset (first 5 users, first 5 movies):")
    print(X_completed[:5, :5])

if __name__ == '__main__':
    main()
