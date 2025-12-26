import numpy as np
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import linkage
from .base import BaseClusterer

class HierarchicalClusterer(BaseClusterer):
    """
    Hierarchical (Agglomerative) clustering with various linkage methods.

    Wrapper around sklearn.cluster.AgglomerativeClustering.
    """

    def __init__(self, n_clusters=3, linkage='ward', metric='euclidean'):
        """
        Parameters:
            n_clusters: int - number of clusters
            linkage: str - linkage criterion ('single', 'complete', 'average', 'ward')
            metric: str - distance metric ('euclidean', 'manhattan', 'cosine')
                         Note: 'ward' linkage only works with 'euclidean' metric
        """
        super().__init__()

        # Validate linkage and metric combination
        if linkage == 'ward' and metric != 'euclidean':
            print(f"Warning: ward linkage requires euclidean metric, changing metric to euclidean")
            metric = 'euclidean'

        self.model = AgglomerativeClustering(n_clusters=n_clusters,
                                            linkage=linkage,
                                            metric=metric if linkage != 'ward' else 'euclidean')
        self.n_clusters_ = n_clusters
        self.linkage_method = linkage
        self.metric = metric
        self.linkage_matrix_ = None

    def fit(self, X):
        """
        Fit hierarchical clustering model to data X.

        Parameters:
            X: np.ndarray - feature matrix (n_samples, n_features)

        Returns:
            self
        """
        # Fit sklearn's AgglomerativeClustering
        self.model.fit(X)
        self.labels_ = self.model.labels_

        # Compute linkage matrix for dendrogram visualization
        # Note: scipy's linkage uses different algorithm but produces similar dendrogram
        self.linkage_matrix_ = linkage(X, method=self.linkage_method, metric=self.metric)

        return self

    def predict(self, X):
        """
        Hierarchical clustering doesn't support prediction on new data.

        Raises:
            NotImplementedError
        """
        raise NotImplementedError(
            "Hierarchical clustering doesn't support prediction on new data. "
            "Use fit_predict() on the entire dataset instead."
        )
