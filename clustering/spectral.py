import numpy as np
from sklearn.cluster import SpectralClustering
from .base import BaseClusterer

class SpectralClusterer(BaseClusterer):
    """
    Spectral Clustering using graph-based methods.

    Wrapper around sklearn.cluster.SpectralClustering.

    Key characteristics:
    - Effective for non-convex cluster shapes (e.g., moons, circles)
    - Uses graph connectivity and eigenvalues of similarity matrix
    - Can handle complex cluster geometries that K-Means cannot
    """

    def __init__(self, n_clusters=3, affinity='rbf', gamma=1.0, n_neighbors=10,
                 random_state=42):
        """
        Parameters:
            n_clusters: int - number of clusters
            affinity: str - how to construct the affinity matrix
                - 'rbf': RBF (Gaussian) kernel
                - 'nearest_neighbors': k-nearest neighbors graph
                - 'precomputed': interpret X as a precomputed affinity matrix
            gamma: float - kernel coefficient for RBF kernel (higher = more local)
            n_neighbors: int - number of neighbors for nearest_neighbors affinity
            random_state: int - random seed
        """
        super().__init__()

        # Configure based on affinity type
        if affinity == 'rbf':
            self.model = SpectralClustering(n_clusters=n_clusters,
                                           affinity=affinity,
                                           gamma=gamma,
                                           random_state=random_state)
        elif affinity == 'nearest_neighbors':
            self.model = SpectralClustering(n_clusters=n_clusters,
                                           affinity=affinity,
                                           n_neighbors=n_neighbors,
                                           random_state=random_state)
        else:
            self.model = SpectralClustering(n_clusters=n_clusters,
                                           affinity=affinity,
                                           random_state=random_state)

        self.n_clusters_ = n_clusters
        self.affinity = affinity
        self.gamma = gamma
        self.n_neighbors = n_neighbors

    def fit(self, X):
        """
        Fit Spectral Clustering model to data X.

        Note: Spectral clustering performs fit and predict in one step internally.

        Parameters:
            X: np.ndarray - feature matrix (n_samples, n_features)
                           or affinity matrix if affinity='precomputed'

        Returns:
            self
        """
        self.labels_ = self.model.fit_predict(X)
        return self

    def predict(self, X):
        """
        Spectral clustering doesn't support prediction on new data.

        The algorithm is based on the graph Laplacian which requires
        the full dataset. New points would need to be incorporated
        into the affinity matrix and the entire clustering recomputed.

        Raises:
            NotImplementedError
        """
        raise NotImplementedError(
            "Spectral clustering doesn't support prediction on new data. "
            "Use fit_predict() on the entire dataset instead."
        )
