import numpy as np
from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    homogeneity_score,
    completeness_score,
    v_measure_score
)

def compute_internal_metrics(X, labels):
    """
    Compute internal clustering evaluation metrics (no ground truth needed).

    Parameters:
        X: np.ndarray - feature matrix (n_samples, n_features)
        labels: np.ndarray - cluster labels (n_samples,)

    Returns:
        dict: {
            'silhouette_score': float ([-1, 1], higher is better),
            'calinski_harabasz': float (higher is better),
            'davies_bouldin': float (lower is better)
        }
    """
    # Check for valid clustering (at least 2 clusters and less than n_samples)
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)

    if n_clusters < 2 or n_clusters >= len(labels):
        return {
            'silhouette_score': -1.0,
            'calinski_harabasz': 0.0,
            'davies_bouldin': float('inf')
        }

    try:
        return {
            'silhouette_score': silhouette_score(X, labels),
            'calinski_harabasz': calinski_harabasz_score(X, labels),
            'davies_bouldin': davies_bouldin_score(X, labels)
        }
    except Exception as e:
        print(f"Warning: Error computing internal metrics: {e}")
        return {
            'silhouette_score': -1.0,
            'calinski_harabasz': 0.0,
            'davies_bouldin': float('inf')
        }


def compute_external_metrics(y_true, y_pred):
    """
    Compute external clustering evaluation metrics (requires ground truth).

    Parameters:
        y_true: np.ndarray - ground truth labels (n_samples,)
        y_pred: np.ndarray - predicted cluster labels (n_samples,)

    Returns:
        dict: {
            'adjusted_rand_index': float ([-1, 1], higher is better),
            'normalized_mutual_info': float ([0, 1], higher is better),
            'homogeneity': float ([0, 1], higher is better),
            'completeness': float ([0, 1], higher is better),
            'v_measure': float ([0, 1], higher is better)
        }
    """
    try:
        return {
            'adjusted_rand_index': adjusted_rand_score(y_true, y_pred),
            'normalized_mutual_info': normalized_mutual_info_score(y_true, y_pred),
            'homogeneity': homogeneity_score(y_true, y_pred),
            'completeness': completeness_score(y_true, y_pred),
            'v_measure': v_measure_score(y_true, y_pred)
        }
    except Exception as e:
        print(f"Warning: Error computing external metrics: {e}")
        return {
            'adjusted_rand_index': 0.0,
            'normalized_mutual_info': 0.0,
            'homogeneity': 0.0,
            'completeness': 0.0,
            'v_measure': 0.0
        }


def compute_silhouette_samples_values(X, labels):
    """
    Compute silhouette coefficient for each sample (for silhouette plot visualization).

    Parameters:
        X: np.ndarray - feature matrix (n_samples, n_features)
        labels: np.ndarray - cluster labels (n_samples,)

    Returns:
        silhouette_vals: np.ndarray - silhouette coefficient for each sample (n_samples,)
    """
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)

    if n_clusters < 2 or n_clusters >= len(labels):
        return np.zeros(len(labels))

    try:
        return silhouette_samples(X, labels)
    except Exception as e:
        print(f"Warning: Error computing silhouette samples: {e}")
        return np.zeros(len(labels))
