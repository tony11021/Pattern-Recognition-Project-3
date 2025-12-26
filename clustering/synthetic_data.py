import numpy as np
from sklearn.datasets import make_blobs, make_moons, make_circles, make_classification

def generate_blobs_2d(n_samples=300, n_centers=3, cluster_std=1.0, random_state=42):
    """
    Generate 2D blob clusters for visualization.

    Parameters:
        n_samples: int - total number of samples
        n_centers: int - number of cluster centers
        cluster_std: float - standard deviation of clusters
        random_state: int - random seed

    Returns:
        X: np.ndarray - feature matrix (n_samples, 2)
        y: np.ndarray - ground truth labels (n_samples,)
    """
    X, y = make_blobs(n_samples=n_samples, n_features=2, centers=n_centers,
                      cluster_std=cluster_std, random_state=random_state)
    return X, y


def generate_blobs_3d(n_samples=300, n_centers=4, cluster_std=1.0, random_state=42):
    """
    Generate 3D blob clusters.

    Parameters:
        n_samples: int - total number of samples
        n_centers: int - number of cluster centers
        cluster_std: float - standard deviation of clusters
        random_state: int - random seed

    Returns:
        X: np.ndarray - feature matrix (n_samples, 3)
        y: np.ndarray - ground truth labels (n_samples,)
    """
    X, y = make_blobs(n_samples=n_samples, n_features=3, centers=n_centers,
                      cluster_std=cluster_std, random_state=random_state)
    return X, y


def generate_moons(n_samples=300, noise=0.1, random_state=42):
    """
    Generate two interleaving half circles (challenging for K-Means).

    Parameters:
        n_samples: int - total number of samples
        noise: float - standard deviation of Gaussian noise
        random_state: int - random seed

    Returns:
        X: np.ndarray - feature matrix (n_samples, 2)
        y: np.ndarray - ground truth labels (n_samples,)
    """
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    return X, y


def generate_circles(n_samples=300, noise=0.05, factor=0.5, random_state=42):
    """
    Generate concentric circles (challenging for K-Means).

    Parameters:
        n_samples: int - total number of samples
        noise: float - standard deviation of Gaussian noise
        factor: float - scale factor between inner and outer circle (0 < factor < 1)
        random_state: int - random seed

    Returns:
        X: np.ndarray - feature matrix (n_samples, 2)
        y: np.ndarray - ground truth labels (n_samples,)
    """
    X, y = make_circles(n_samples=n_samples, noise=noise, factor=factor,
                       random_state=random_state)
    return X, y


def generate_anisotropic_blobs(n_samples=300, n_centers=3, random_state=42):
    """
    Generate anisotropically distributed blobs (elongated clusters).

    This tests clustering algorithms' sensitivity to cluster shape.

    Parameters:
        n_samples: int - total number of samples
        n_centers: int - number of cluster centers
        random_state: int - random seed

    Returns:
        X: np.ndarray - feature matrix (n_samples, 2)
        y: np.ndarray - ground truth labels (n_samples,)
    """
    X, y = make_blobs(n_samples=n_samples, n_features=2, centers=n_centers,
                      random_state=random_state)

    # Apply transformation to make clusters elongated
    transformation = [[0.6, -0.6], [-0.4, 0.8]]
    X = np.dot(X, transformation)

    return X, y


def generate_varying_density_blobs(n_samples=300, random_state=42):
    """
    Generate blobs with varying densities (challenges DBSCAN parameter tuning).

    Parameters:
        n_samples: int - total number of samples
        random_state: int - random seed

    Returns:
        X: np.ndarray - feature matrix (n_samples, 2)
        y: np.ndarray - ground truth labels (n_samples,)
    """
    np.random.seed(random_state)

    # Create 3 clusters with different densities
    n1, n2, n3 = n_samples // 3, n_samples // 3, n_samples - 2*(n_samples // 3)

    # Dense cluster
    X1 = np.random.randn(n1, 2) * 0.5 + np.array([0, 0])
    y1 = np.zeros(n1)

    # Medium density cluster
    X2 = np.random.randn(n2, 2) * 1.0 + np.array([5, 5])
    y2 = np.ones(n2)

    # Sparse cluster
    X3 = np.random.randn(n3, 2) * 2.0 + np.array([10, 0])
    y3 = np.ones(n3) * 2

    X = np.vstack([X1, X2, X3])
    y = np.hstack([y1, y2, y3])

    return X, y.astype(int)


def generate_unbalanced_blobs(n_samples=300, random_state=42):
    """
    Generate clusters with unbalanced sizes.

    Parameters:
        n_samples: int - total number of samples
        random_state: int - random seed

    Returns:
        X: np.ndarray - feature matrix (n_samples, 2)
        y: np.ndarray - ground truth labels (n_samples,)
    """
    # Create clusters with different sizes: 60%, 30%, 10%
    n1 = int(n_samples * 0.6)
    n2 = int(n_samples * 0.3)
    n3 = n_samples - n1 - n2

    np.random.seed(random_state)

    # Large cluster
    X1 = np.random.randn(n1, 2) * 1.0 + np.array([0, 0])
    y1 = np.zeros(n1)

    # Medium cluster
    X2 = np.random.randn(n2, 2) * 1.0 + np.array([5, 0])
    y2 = np.ones(n2)

    # Small cluster
    X3 = np.random.randn(n3, 2) * 1.0 + np.array([2.5, 4])
    y3 = np.ones(n3) * 2

    X = np.vstack([X1, X2, X3])
    y = np.hstack([y1, y2, y3])

    return X, y.astype(int)
