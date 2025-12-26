import numpy as np
from sklearn.mixture import GaussianMixture
from .base import BaseClusterer

class GMMClusterer(BaseClusterer):
    """
    Gaussian Mixture Model (GMM) clustering.

    Probabilistic model-based clustering using Expectation-Maximization (EM) algorithm.
    Wrapper around sklearn.mixture.GaussianMixture.

    Key characteristics:
    - Probabilistic clustering (soft assignments)
    - Can model clusters with different shapes via covariance types
    - Provides model selection criteria (BIC, AIC)
    """

    def __init__(self, n_components=3, covariance_type='full', max_iter=100,
                 n_init=1, random_state=42):
        """
        Parameters:
            n_components: int - number of mixture components (clusters)
            covariance_type: str - type of covariance parameters
                - 'full': each component has its own general covariance matrix
                - 'tied': all components share the same general covariance matrix
                - 'diag': each component has its own diagonal covariance matrix
                - 'spherical': each component has its own single variance
            max_iter: int - maximum number of EM iterations
            n_init: int - number of random initializations
            random_state: int - random seed
        """
        super().__init__()
        self.model = GaussianMixture(n_components=n_components,
                                     covariance_type=covariance_type,
                                     max_iter=max_iter,
                                     n_init=n_init,
                                     random_state=random_state)
        self.n_clusters_ = n_components
        self.covariance_type = covariance_type
        self.bic_ = None
        self.aic_ = None
        self.means_ = None
        self.covariances_ = None
        self.converged_ = None

    def fit(self, X):
        """
        Fit GMM model to data X.

        Parameters:
            X: np.ndarray - feature matrix (n_samples, n_features)

        Returns:
            self
        """
        self.model.fit(X)
        self.labels_ = self.model.predict(X)

        # Store model information
        self.bic_ = self.model.bic(X)  # Bayesian Information Criterion (lower is better)
        self.aic_ = self.model.aic(X)  # Akaike Information Criterion (lower is better)
        self.means_ = self.model.means_
        self.covariances_ = self.model.covariances_
        self.converged_ = self.model.converged_

        return self

    def predict(self, X):
        """
        Predict cluster labels for new data X (hard assignment).

        Parameters:
            X: np.ndarray - feature matrix (n_samples, n_features)

        Returns:
            labels: np.ndarray - predicted cluster labels (n_samples,)
        """
        return self.model.predict(X)

    def predict_proba(self, X):
        """
        Predict cluster membership probabilities for new data X (soft assignment).

        Parameters:
            X: np.ndarray - feature matrix (n_samples, n_features)

        Returns:
            probabilities: np.ndarray - cluster membership probabilities (n_samples, n_components)
        """
        return self.model.predict_proba(X)

    def score(self, X):
        """
        Compute the per-sample average log-likelihood of the given data X.

        Parameters:
            X: np.ndarray - feature matrix (n_samples, n_features)

        Returns:
            log_likelihood: float
        """
        return self.model.score(X)
