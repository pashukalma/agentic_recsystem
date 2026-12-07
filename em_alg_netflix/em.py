"""Mixture model for matrix completion"""
from typing import Tuple
import numpy as np
from scipy.special import logsumexp
from common import GaussianMixture


def estep(X: np.ndarray, mixture: GaussianMixture) -> Tuple[np.ndarray, float]:
    """E-step: Softly assigns each datapoint to a gaussian component

    Args:
        X: (n, d) array holding the data, with incomplete entries (set to 0)
        mixture: the current gaussian mixture

    Returns:
        np.ndarray: (n, K) array holding the soft counts
            for all components for all examples
        float: log-likelihood of the assignment
    """
    n, d = X.shape
    K, _ = mixture.mu.shape
    post = np.zeros((n, K))
    log_lh = np.zeros((n, K))

    for i in range(n):
        # Identify coordinates with observed ratings
        observed_indices = np.where(X[i] != 0)[0]
        d_i = len(observed_indices)
        for j in range(K):
            # Compute the squared difference only on observed coordinates
            diff = X[i, observed_indices] - mixture.mu[j, observed_indices]
            # Gaussian exponent term
            exponent = -np.sum(diff ** 2) / (2.0 * mixture.var[j])
            # Spherical Gaussian normalization constant in log space
            log_coeff = - (d_i / 2.0) * np.log(2.0 * np.pi * mixture.var[j])
            log_lh[i, j] = log_coeff + exponent

    # Incorporate the component weights
    log_weighted = log_lh + np.log(mixture.p + 1e-16)

    # Numerically stable calculation using logsumexp
    log_total = logsumexp(log_weighted, axis=1, keepdims=True)
    
    # Compute posterior soft counts and log-likelihood
    post = np.exp(log_weighted - log_total)
    total_log_likelihood = float(np.sum(log_total))

    return post, total_log_likelihood


def mstep(X: np.ndarray, post: np.ndarray, mixture: GaussianMixture,
          min_variance: float = .25) -> GaussianMixture:
    """M-step: Updates the gaussian mixture by maximizing the log-likelihood
    of the weighted dataset

    Args:
        X: (n, d) array holding the data, with incomplete entries (set to 0)
        post: (n, K) array holding the soft counts
            for all components for all examples
        mixture: the current gaussian mixture
        min_variance: the minimum variance for each gaussian

    Returns:
        GaussianMixture: the new gaussian mixture
    """
    n, d = X.shape
    K = post.shape[1]

    n_hat = np.sum(post, axis=0)
    p = n_hat / n

    mu = np.zeros((K, d))
    var = np.zeros(K)

    # Update means coordinate-by-coordinate
    for j in range(K):
        for l in range(d):
            # Only average over users who have rated movie l
            rated_users = np.where(X[:, l] != 0)[0]
            sum_post_rated = np.sum(post[rated_users, j])
            if sum_post_rated >= 1:
                mu[j, l] = np.sum(post[rated_users, j] * X[rated_users, l]) / sum_post_rated
            else:
                # If no users (or negligible soft count) rated movie l, keep the original mean component
                mu[j, l] = mixture.mu[j, l]

    # Update variances
    for j in range(K):
        weighted_sum_sq_diff = 0.0
        sum_rated_dims = 0.0
        for i in range(n):
            rated_indices = np.where(X[i] != 0)[0]
            diff = X[i, rated_indices] - mu[j, rated_indices]
            weighted_sum_sq_diff += post[i, j] * np.sum(diff ** 2)
            sum_rated_dims += post[i, j] * len(rated_indices)

        # Enforce minimum variance boundary constraint
        var[j] = max(weighted_sum_sq_diff / sum_rated_dims, min_variance)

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
    while (prev_log_lh is None or log_lh - prev_log_lh > 1e-6 * abs(log_lh)):
        prev_log_lh = log_lh
        post, log_lh = estep(X, mixture)
        mixture = mstep(X, post, mixture)

    return mixture, post, log_lh


def fill_matrix(X: np.ndarray, mixture: GaussianMixture) -> np.ndarray:
    """Fills an incomplete matrix according to a mixture model

    Args:
        X: (n, d) array of incomplete data (incomplete entries =0)
        mixture: a mixture of gaussians

    Returns
        np.ndarray: a (n, d) array with completed data
    """
    X_pred = X.copy()
    n, d = X.shape
    post, _ = estep(X, mixture)

    for i in range(n):
        unrated_indices = np.where(X[i] == 0)[0]
        if len(unrated_indices) > 0:
            # Calculate predicted score using posterior-weighted expectations
            X_pred[i, unrated_indices] = post[i] @ mixture.mu[:, unrated_indices]

    return X_pred
