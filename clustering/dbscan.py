import numpy as np
from sklearn.cluster import DBSCAN
from .base import BaseClusterer

class DBSCANClusterer(BaseClusterer):
    """
    DBSCAN (Density-Based Spatial Clustering of Applications with Noise).

    Wrapper around sklearn.cluster.DBSCAN.

    Key characteristics:
    - Does NOT require pre-specifying number of clusters
    - Can identify noise points (label = -1)
    - Number of clusters determined automatically based on data density
    """

    def __init__(self, eps=0.5, min_samples=5, metric='euclidean'):
        """
        Parameters:
            eps: float - maximum distance between two samples for one to be
                        considered as in the neighborhood of the other
            min_samples: int - minimum number of samples in a neighborhood
                              for a point to be considered as a core point
            metric: str - distance metric ('euclidean', 'manhattan', 'cosine', etc.)
        """
        super().__init__()
        self.model = DBSCAN(eps=eps, min_samples=min_samples, metric=metric)
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.core_sample_indices_ = None
        self.n_noise_ = 0

    def fit(self, X):
        """
        Fit DBSCAN model to data X.

        Parameters:
            X: np.ndarray - feature matrix (n_samples, n_features)

        Returns:
            self
        """
        self.model.fit(X)
        self.labels_ = self.model.labels_

        # Count clusters (excluding noise points labeled as -1)
        unique_labels = np.unique(self.labels_)
        self.n_clusters_ = len(unique_labels) - (1 if -1 in unique_labels else 0)

        # Identify core samples and noise points
        self.core_sample_indices_ = self.model.core_sample_indices_
        self.n_noise_ = np.sum(self.labels_ == -1)

        return self

    def predict(self, X):
        """
        DBSCAN doesn't support prediction on new data.

        The algorithm is based on density estimation which requires
        the full dataset. New points would need to be incorporated
        into the clustering process.

        Raises:
            NotImplementedError
        """
        raise NotImplementedError(
            "DBSCAN doesn't support prediction on new data. "
            "Use fit_predict() on the entire dataset instead."
        )

    def get_noise_points(self):
        """
        Get indices of noise points (points not belonging to any cluster).

        Returns:
            noise_indices: np.ndarray - indices of noise points
        """
        return np.where(self.labels_ == -1)[0]

    def get_core_points(self):
        """
        Get indices of core points.

        Returns:
            core_indices: np.ndarray - indices of core points
        """
        return self.core_sample_indices_
