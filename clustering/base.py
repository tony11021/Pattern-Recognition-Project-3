from abc import ABC, abstractmethod
import numpy as np

class BaseClusterer(ABC):
    """
    Abstract base class for clustering algorithms.

    All clustering algorithms should inherit from this class and implement
    the fit() and predict() methods.
    """

    def __init__(self):
        self.labels_ = None
        self.n_clusters_ = None

    @abstractmethod
    def fit(self, X: np.ndarray):
        """
        Fit the clustering model to data X.

        Parameters:
            X: np.ndarray - feature matrix (n_samples, n_features)

        Returns:
            self
        """
        raise NotImplementedError("fit method not implemented")

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster labels for new data X.

        Note: Not all clustering algorithms support prediction on new data
        (e.g., DBSCAN, Spectral Clustering)

        Parameters:
            X: np.ndarray - feature matrix (n_samples, n_features)

        Returns:
            labels: np.ndarray - predicted cluster labels (n_samples,)
        """
        raise NotImplementedError("predict method not implemented")

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Fit the model and predict cluster labels in one step.

        Parameters:
            X: np.ndarray - feature matrix (n_samples, n_features)

        Returns:
            labels: np.ndarray - cluster labels (n_samples,)
        """
        self.fit(X)
        return self.labels_
