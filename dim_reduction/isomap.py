# dim_reduction/isomap.py
import numpy as np
from sklearn.manifold import Isomap as SklearnIsomap
import warnings

class ISOMAP:
    def __init__(self, n_neighbors=5, n_components=2, metric='euclidean'):
        """
        ISOMAP (Isometric Mapping) for nonlinear dimensionality reduction.

        ISOMAP discovers the underlying nonlinear manifold by preserving geodesic
        distances (distances along the manifold) rather than Euclidean distances.

        Parameters:
        -----------
        n_neighbors : int, default=5
            Number of neighbors to consider for each point when constructing the
            neighborhood graph. This is the most important hyperparameter.
            - Too small (< 3): Graph may be disconnected
            - Too large (> 20): May cause "short-circuit" problem
            - Recommended: 5-15 for most datasets

        n_components : int, default=2
            Number of dimensions in the embedding space.
            Must be less than the number of features.

        metric : str, default='euclidean'
            Distance metric to use. Options: 'euclidean', 'manhattan', 'minkowski', etc.
            See sklearn.metrics.pairwise_distances for all options.
        """
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.metric = metric
        self.model = None

    def fit(self, X, y=None):
        """
        Fit ISOMAP model on training data.

        Note: ISOMAP is unsupervised, so y is ignored (included for API consistency).

        Parameters:
        -----------
        X : numpy.ndarray, shape (n_samples, n_features)
            Training data
        y : numpy.ndarray, optional (ignored)
            Target labels (not used, included for consistency with LDA)

        Returns:
        --------
        self : object
            Returns the instance itself
        """
        # Validate n_components
        n_samples, n_features = X.shape
        max_components = min(n_samples, n_features)

        if self.n_components > max_components:
            warnings.warn(
                f"n_components={self.n_components} is too large for data with "
                f"{n_samples} samples and {n_features} features. "
                f"Setting to {max_components}."
            )
            self.n_components = max_components

        # Validate n_neighbors
        if self.n_neighbors >= n_samples:
            warnings.warn(
                f"n_neighbors={self.n_neighbors} is >= n_samples={n_samples}. "
                f"Setting to {n_samples - 1}."
            )
            self.n_neighbors = n_samples - 1

        # Create and fit sklearn ISOMAP
        self.model = SklearnIsomap(
            n_neighbors=self.n_neighbors,
            n_components=self.n_components,
            metric=self.metric,
            n_jobs=-1  # Use all available CPU cores for speed
        )

        try:
            self.model.fit(X)
        except ValueError as e:
            if "number of connected components" in str(e).lower():
                raise ValueError(
                    f"ISOMAP failed: The neighborhood graph is not connected. "
                    f"Try increasing n_neighbors (current: {self.n_neighbors}). "
                    f"Original error: {e}"
                )
            else:
                raise

        return self

    def transform(self, X):
        """
        Transform data using fitted ISOMAP model.

        Parameters:
        -----------
        X : numpy.ndarray, shape (n_samples, n_features)
            Data to transform

        Returns:
        --------
        X_transformed : numpy.ndarray, shape (n_samples, n_components)
            Transformed data in the embedding space
        """
        if self.model is None:
            raise RuntimeError("ISOMAP must be fitted before transform. Call fit() first.")

        return self.model.transform(X)

    def fit_transform(self, X, y=None):
        """
        Fit ISOMAP and transform data in one step.

        Parameters:
        -----------
        X : numpy.ndarray, shape (n_samples, n_features)
            Training data
        y : numpy.ndarray, optional (ignored)
            Target labels (not used)

        Returns:
        --------
        X_transformed : numpy.ndarray, shape (n_samples, n_components)
            Transformed data
        """
        self.fit(X, y)
        return self.transform(X)

    def get_reconstruction_error(self):
        """
        Get the reconstruction error after fitting.

        The reconstruction error indicates how well the embedding preserves
        the original geodesic distances. Lower is better.

        Returns:
        --------
        error : float
            Reconstruction error
        """
        if self.model is None:
            raise RuntimeError("ISOMAP must be fitted first. Call fit() before this method.")

        return self.model.reconstruction_error()

    def print_info(self):
        """
        Print information about the fitted ISOMAP model.
        Useful for understanding the embedding quality.
        """
        if self.model is None:
            raise RuntimeError("ISOMAP must be fitted first. Call fit() before this method.")

        print("\n" + "="*60)
        print("ISOMAP Model Information")
        print("="*60)
        print(f"Number of neighbors (k): {self.n_neighbors}")
        print(f"Number of components: {self.n_components}")
        print(f"Distance metric: {self.metric}")
        print(f"Reconstruction error: {self.model.reconstruction_error():.4f}")
        print("="*60 + "\n")
