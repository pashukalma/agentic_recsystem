### Collaborative Filtering & Matrix Completion via Gaussian Mixture Models

This notebook demonstrates a probabilistic approach to collaborative filtering using a **Gaussian Mixture Model (GMM)** trained via the **Expectation-Maximization (EM)** algorithm on a sparse, partially observed subset of the Netflix Movie Ratings dataset. The goal is to predict missing user ratings by clustering users into probabilistic behavioral profiles.

---

#### 📖 Problem Formulation

Standard collaborative filtering algorithms often struggle with highly sparse data matrices. We model user behavior as a mixture of $K$ distinct latent profiles. Because actual user vectors are incomplete, we extend standard GMMs by:
1. **Marginalization**: Evaluating likelihoods only over observed ratings $C_u$, effectively integrating out unobserved ratings $H_u$.
2. **Log-Domain Operations**: Calculating posteriors and log-sum-exponents in log-space to ensure absolute numerical stability against floating-point underflow/overflow.
3. **Variance Constraints**: Imposing a lower bound on mixture variances ($\sigma^2 \ge 0.25$) to prevent cluster collapse.



#### 🛠️ Implementation Highlights

* **`gm_init`**: Randomly initializes spherical cluster centers and covariance structures.
* **`estep2`**: Employs `scipy.special.logsumexp` to compute stable, marginalized posterior probabilities $p(j|u)$ over observed dimensions.
* **`mstep`**: Re-estimates mixture weights $\pi_j$, coordinate-wise cluster means $\mu_j$, and constrained cluster variances $\sigma_j^2$.
* **`fill_matrix`**: Reconstructs missing movie entries using soft, probability-weighted profiles.



#### 📊 Experimental Evaluation (K = 12, Seed = 1)

We benchmarked the GMM EM algorithm against a hard-assignment **K-means clustering baseline**:

* **K-means Baseline RMSE**: `0.89030` 
* **GMM EM Reconstruction RMSE**: **`0.48049`** (🏆 **~46% Error Reduction**)

#### Why GMM EM Outperforms K-Means
* **Soft Probabilistic Membership**: Instead of forcing users into a single rigid cluster, GMM handles mixed preferences smoothly via fractional assignments.
* **Adaptive Cluster Scales**: GMM models cluster-specific variances, allowing it to naturally adapt to varied rating distributions and noises.