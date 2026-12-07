"""Mixture model using EM"""
from typing import Tuple
import numpy as np
from common import GaussianMixture

def estep(X: np.ndarray, mixture: GaussianMixture) -> Tuple[np.ndarray, float]:
    """E-step: Softly assigns each datapoint to a gaussian component

    Args:
        X: (n, d) array holding the data
        mixture: the current gaussian mixture

    Returns:
        np.ndarray: (n, K) array holding the soft counts
            for all components for all examples
        float: log-likelihood of the assignment
    """
    n, d = X.shape
    K, _ = mixture.mu.shape
    
    # Calculate probability density of each point for each cluster
    # N(x; mu, var) = (2 * pi * var)^(-d/2) * exp(-||x - mu||^2 / (2 * var))
    # We can do this in log space for numerical stability
    
    log_lh = np.zeros((n, K))
    for j in range(K):
        mu_j = mixture.mu[j]
        var_j = mixture.var[j]
        # log of coefficient: - (d/2) * log(2 * pi * var)
        log_coeff = - (d / 2.0) * np.log(2 * np.pi * var_j)
        # exponent: - ||x - mu||^2 / (2 * var)
        diff = X - mu_j
        exponent = - np.sum(diff ** 2, axis=1) / (2.0 * var_j)
        log_lh[:, j] = log_coeff + exponent
    
    # Add log of mixing weights
    log_weighted = log_lh + np.log(mixture.p + 1e-16)
    
    # log_sum_exp trick for normalization and total log-likelihood
    max_log_weighted = np.max(log_weighted, axis=1, keepdims=True)
    sum_exp = np.sum(np.exp(log_weighted - max_log_weighted), axis=1, keepdims=True)
    log_total = max_log_weighted + np.log(sum_exp)
    
    # Posterior probability
    post = np.exp(log_weighted - log_total)
    
    # Total log-likelihood
    total_log_lh = np.sum(log_total)
    
    return post, float(total_log_lh)

def mstep(X: np.ndarray, post: np.ndarray) -> GaussianMixture:
    """M-step: Updates the gaussian mixture by maximizing the log-likelihood
    of the weighted dataset

    Args:
        X: (n, d) array holding the data
        post: (n, K) array holding the soft counts
            for all components for all examples

    Returns:
        GaussianMixture: the new gaussian mixture
    """
    n, d = X.shape
    _, K = post.shape
    
    n_hat = np.sum(post, axis=0)
    p = n_hat / n
    
    mu = np.zeros((K, d))
    var = np.zeros(K)
    
    for j in range(K):
        # Update mean
        mu[j] = np.sum(post[:, j:j+1] * X, axis=0) / n_hat[j]
        # Update variance
        diff = X - mu[j]
        var[j] = np.sum(post[:, j] * np.sum(diff ** 2, axis=1)) / (d * n_hat[j])
        
    return GaussianMixture(mu, var, p)

def run(X: np.ndarray, mixture: GaussianMixture,
        post: np.ndarray) -> Tuple[GaussianMixture, np.ndarray, float]:
    """Runs the mixture model

    Args:
        X: (n, d) array holding the data
        post: (n, K) array holding the soft counts
            for all components for all examples

    Returns:
        GaussianMixture: the new gaussian mixture
        np.ndarray: (n, K) array holding the soft counts
            for all components for all examples
        float: log-likelihood of the current assignment
    """
    prev_log_lh = None
    log_lh = None
    while (prev_log_lh is None or log_lh - prev_log_lh > 1e-6):
        prev_log_lh = log_lh
        post, log_lh = estep(X, mixture)
        mixture = mstep(X, post)
        
    return mixture, post, log_lh
