# dim_reduction/pca.py
import numpy as np

class PCA:
    def __init__(self, n_components=None):
        """
        Principal Component Analysis (PCA) for dimensionality reduction.

        Parameters:
        -----------
        n_components : int, optional
            Number of principal components to retain.
            If None, all components are kept.
            Must be in range [1, min(n_samples, n_features)]
        """
        self.n_components = n_components
        self.W = None  # Projection matrix (eigenvectors)
        self.mean_ = None  # Mean of training data
        self.eigenvalues_ = None  # Eigenvalues (variance explained by each component)
        self.explained_variance_ratio_ = None  # Proportion of variance explained

    def fit(self, X):
        """
        Compute the principal components from training data.

        Parameters:
        -----------
        X : numpy.ndarray, shape (n_samples, n_features)
            Training data

        Returns:
        --------
        self : object
            Returns the instance itself
        """
        n_samples, n_features = X.shape

        # Compute mean and center the data
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_

        # Compute covariance matrix
        # Cov = (1/n) * X^T X
        cov_matrix = (X_centered.T @ X_centered) / (n_samples - 1)

        # Compute eigenvalues and eigenvectors
        eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

        # Sort by eigenvalues in descending order
        sorted_indices = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]

        # Handle real parts (in case of numerical errors producing small imaginary parts)
        eigenvalues = eigenvalues.real
        eigenvectors = eigenvectors.real

        # Set default n_components if not specified
        if self.n_components is None:
            self.n_components = min(n_samples, n_features)

        # Validate n_components
        max_components = min(n_samples, n_features)
        if self.n_components > max_components:
            print(f"Warning: n_components={self.n_components} is too large. "
                  f"Setting to maximum possible value: {max_components}")
            self.n_components = max_components

        # Store eigenvalues and compute explained variance ratio
        self.eigenvalues_ = eigenvalues
        total_variance = np.sum(eigenvalues)
        self.explained_variance_ratio_ = eigenvalues / total_variance

        # Select top n_components eigenvectors as projection matrix
        self.W = eigenvectors[:, :self.n_components]

        return self

    def transform(self, X):
        """
        Project data onto the principal components.

        Parameters:
        -----------
        X : numpy.ndarray, shape (n_samples, n_features)
            Data to transform

        Returns:
        --------
        X_transformed : numpy.ndarray, shape (n_samples, n_components)
            Transformed data
        """
        if self.W is None:
            raise RuntimeError("PCA must be fitted before transform. Call fit() first.")

        # Center the data using training mean
        X_centered = X - self.mean_

        # Project onto principal components
        return X_centered @ self.W

    def fit_transform(self, X):
        """
        Fit PCA and transform data in one step.

        Parameters:
        -----------
        X : numpy.ndarray, shape (n_samples, n_features)
            Training data

        Returns:
        --------
        X_transformed : numpy.ndarray, shape (n_samples, n_components)
            Transformed data
        """
        self.fit(X)
        return self.transform(X)

    def get_explained_variance_ratio(self):
        """
        Get the proportion of variance explained by each principal component.

        Returns:
        --------
        explained_variance_ratio : numpy.ndarray
            Array of variance ratios for each component
        """
        if self.explained_variance_ratio_ is None:
            raise RuntimeError("PCA must be fitted first. Call fit() before this method.")
        return self.explained_variance_ratio_

    def get_cumulative_variance_ratio(self):
        """
        Get cumulative variance explained by components.
        Useful for deciding how many components to retain.

        Returns:
        --------
        cumulative_variance : numpy.ndarray
            Cumulative sum of explained variance ratios
        """
        if self.explained_variance_ratio_ is None:
            raise RuntimeError("PCA must be fitted first. Call fit() before this method.")
        return np.cumsum(self.explained_variance_ratio_)

    def print_variance_info(self, n_components_to_show=None):
        """
        Print information about variance explained by each component.
        Helps in deciding the optimal number of components.

        Parameters:
        -----------
        n_components_to_show : int, optional
            Number of components to display. If None, shows all.
        """
        if self.explained_variance_ratio_ is None:
            raise RuntimeError("PCA must be fitted first. Call fit() before this method.")

        if n_components_to_show is None:
            n_components_to_show = len(self.explained_variance_ratio_)

        cumulative = self.get_cumulative_variance_ratio()

        print("\n" + "="*60)
        print("PCA Variance Analysis")
        print("="*60)
        print(f"{'PC':<6} {'Variance %':<15} {'Cumulative %':<15}")
        print("-"*60)

        for i in range(min(n_components_to_show, len(self.explained_variance_ratio_))):
            print(f"PC{i+1:<4} {self.explained_variance_ratio_[i]*100:>6.2f}%"
                  f"          {cumulative[i]*100:>6.2f}%")

        print("="*60 + "\n")

    def get_projection_matrix(self):
        """
        Return the projection matrix (principal components).

        Returns:
        --------
        W : numpy.ndarray
            Projection matrix of shape (n_features, n_components)
        """
        if self.W is None:
            raise RuntimeError("PCA must be fitted first. Call fit() before this method.")
        return self.W