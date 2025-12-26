import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from .base import BaseClusterer

class KMeansClusterer(BaseClusterer):
    """
    K-Means clustering with K-Means++ initialization.

    Wrapper around sklearn.cluster.KMeans.
    """

    def __init__(self, n_clusters=3, init='k-means++', max_iter=300, n_init=10, random_state=42):
        """
        Parameters:
            n_clusters: int - number of clusters
            init: str - initialization method ('k-means++' or 'random')
            max_iter: int - maximum number of iterations
            n_init: int - number of times the algorithm runs with different centroid seeds
            random_state: int - random seed
        """
        super().__init__()
        self.model = KMeans(n_clusters=n_clusters, init=init, max_iter=max_iter,
                           n_init=n_init, random_state=random_state)
        self.n_clusters_ = n_clusters
        self.cluster_centers_ = None
        self.inertia_ = None

    def fit(self, X):
        """
        Fit K-Means model to data X.

        Parameters:
            X: np.ndarray - feature matrix (n_samples, n_features)

        Returns:
            self
        """
        self.model.fit(X)
        self.labels_ = self.model.labels_
        self.cluster_centers_ = self.model.cluster_centers_
        self.inertia_ = self.model.inertia_  # Within-cluster sum of squares
        return self

    def predict(self, X):
        """
        Predict cluster labels for new data X.

        Parameters:
            X: np.ndarray - feature matrix (n_samples, n_features)

        Returns:
            labels: np.ndarray - predicted cluster labels (n_samples,)
        """
        return self.model.predict(X)


class MiniBatchKMeansClusterer(BaseClusterer):
    """
    Mini-Batch K-Means clustering for large datasets.

    Uses mini-batches to reduce computation time while maintaining similar quality.
    """

    def __init__(self, n_clusters=3, batch_size=100, max_iter=300, n_init=3, random_state=42):
        """
        Parameters:
            n_clusters: int - number of clusters
            batch_size: int - size of mini-batches
            max_iter: int - maximum number of iterations
            n_init: int - number of random initializations
            random_state: int - random seed
        """
        super().__init__()
        self.model = MiniBatchKMeans(n_clusters=n_clusters, batch_size=batch_size,
                                     max_iter=max_iter, n_init=n_init,
                                     random_state=random_state)
        self.n_clusters_ = n_clusters
        self.cluster_centers_ = None
        self.inertia_ = None

    def fit(self, X):
        """
        Fit Mini-Batch K-Means model to data X.

        Parameters:
            X: np.ndarray - feature matrix (n_samples, n_features)

        Returns:
            self
        """
        self.model.fit(X)
        self.labels_ = self.model.labels_
        self.cluster_centers_ = self.model.cluster_centers_
        self.inertia_ = self.model.inertia_
        return self

    def predict(self, X):
        """
        Predict cluster labels for new data X.

        Parameters:
            X: np.ndarray - feature matrix (n_samples, n_features)

        Returns:
            labels: np.ndarray - predicted cluster labels (n_samples,)
        """
        return self.model.predict(X)
