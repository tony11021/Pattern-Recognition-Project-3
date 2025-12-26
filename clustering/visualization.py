import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, silhouette_score

def plot_clusters_2d(X, labels, centers=None, title='Cluster Assignments', save_path=None):
    """
    Plot 2D cluster assignments.

    Parameters:
        X: np.ndarray - 2D feature data (n_samples, 2)
        labels: np.ndarray - cluster labels
        centers: np.ndarray (optional) - cluster centers for K-Means (n_clusters, 2)
        title: str
        save_path: str (optional) - path to save the plot
    """
    plt.figure(figsize=(8, 6))

    # Handle noise points in DBSCAN (label = -1)
    unique_labels = np.unique(labels)

    # Use a colormap
    colors = plt.cm.viridis(np.linspace(0, 1, len(unique_labels)))

    for label_idx, label in enumerate(unique_labels):
        mask = labels == label
        if label == -1:
            # Noise points - plot in black with 'x' marker
            plt.scatter(X[mask, 0], X[mask, 1], c='black', marker='x',
                       s=50, alpha=0.5, label='Noise')
        else:
            plt.scatter(X[mask, 0], X[mask, 1], c=[colors[label_idx]],
                       alpha=0.6, edgecolors='k', s=50, label=f'Cluster {label}')

    if centers is not None:
        plt.scatter(centers[:, 0], centers[:, 1], c='red', marker='X',
                   s=200, edgecolors='k', linewidths=2, label='Centers')

    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title(title)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_clusters_3d(X, labels, title='3D Cluster Assignments', save_path=None):
    """
    Plot 3D cluster assignments.

    Parameters:
        X: np.ndarray - 3D feature data (n_samples, 3)
        labels: np.ndarray - cluster labels
        title: str
        save_path: str (optional) - path to save the plot
    """
    from mpl_toolkits.mplot3d import Axes3D

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    unique_labels = np.unique(labels)
    colors = plt.cm.viridis(np.linspace(0, 1, len(unique_labels)))

    for label_idx, label in enumerate(unique_labels):
        mask = labels == label
        if label == -1:
            ax.scatter(X[mask, 0], X[mask, 1], X[mask, 2],
                      c='black', marker='x', s=50, alpha=0.5, label='Noise')
        else:
            ax.scatter(X[mask, 0], X[mask, 1], X[mask, 2],
                      c=[colors[label_idx]], alpha=0.6, edgecolors='k',
                      s=50, label=f'Cluster {label}')

    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')
    ax.set_zlabel('Feature 3')
    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_high_dim_clusters(X, labels, title='Cluster Assignments (PCA)', save_path=None):
    """
    For high-dimensional data, reduce to 2D using PCA then plot.

    Parameters:
        X: np.ndarray - feature data (n_samples, n_features)
        labels: np.ndarray - cluster labels
        title: str
        save_path: str (optional) - path to save the plot
    """
    if X.shape[1] > 2:
        pca = PCA(n_components=2)
        X_2d = pca.fit_transform(X)
        variance_explained = pca.explained_variance_ratio_
        xlabel = f'PC1 ({variance_explained[0]*100:.1f}%)'
        ylabel = f'PC2 ({variance_explained[1]*100:.1f}%)'
    else:
        X_2d = X
        xlabel, ylabel = 'Feature 1', 'Feature 2'

    plt.figure(figsize=(8, 6))

    unique_labels = np.unique(labels)
    colors = plt.cm.viridis(np.linspace(0, 1, len(unique_labels)))

    for label_idx, label in enumerate(unique_labels):
        mask = labels == label
        if label == -1:
            plt.scatter(X_2d[mask, 0], X_2d[mask, 1],
                       c='black', marker='x', s=50, alpha=0.5, label='Noise')
        else:
            plt.scatter(X_2d[mask, 0], X_2d[mask, 1],
                       c=[colors[label_idx]], alpha=0.6, edgecolors='k',
                       s=50, label=f'Cluster {label}')

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_dendrogram(linkage_matrix, title='Hierarchical Clustering Dendrogram', save_path=None):
    """
    Plot dendrogram for hierarchical clustering.

    Parameters:
        linkage_matrix: np.ndarray - from scipy.cluster.hierarchy.linkage
        title: str
        save_path: str (optional) - path to save the plot
    """
    plt.figure(figsize=(12, 6))
    dendrogram(linkage_matrix, truncate_mode='lastp', p=30,
              leaf_rotation=90, leaf_font_size=10,
              show_contracted=True)
    plt.title(title)
    plt.xlabel('Sample Index or (Cluster Size)')
    plt.ylabel('Distance')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_silhouette(X, labels, metric='euclidean', title='Silhouette Plot', save_path=None):
    """
    Create silhouette plot for cluster quality visualization.

    Parameters:
        X: np.ndarray - feature data
        labels: np.ndarray - cluster labels
        metric: str - distance metric (default 'euclidean')
        title: str
        save_path: str (optional) - path to save the plot
    """
    # Filter out noise points (label = -1) for DBSCAN
    mask = labels != -1
    if not mask.any():
        print("Warning: All points are noise, cannot create silhouette plot")
        return

    X_filtered = X[mask]
    labels_filtered = labels[mask]

    unique_labels = np.unique(labels_filtered)
    n_clusters = len(unique_labels)

    if n_clusters < 2:
        print(f"Warning: Only {n_clusters} cluster(s) found, cannot create silhouette plot")
        return

    try:
        silhouette_vals = silhouette_samples(X_filtered, labels_filtered, metric=metric)
        silhouette_avg = silhouette_score(X_filtered, labels_filtered, metric=metric)

        fig, ax = plt.subplots(figsize=(8, 6))
        y_lower = 10

        for i, label in enumerate(unique_labels):
            cluster_silhouette_vals = silhouette_vals[labels_filtered == label]
            cluster_silhouette_vals.sort()

            size_cluster_i = cluster_silhouette_vals.shape[0]
            y_upper = y_lower + size_cluster_i

            color = plt.cm.viridis(float(i) / n_clusters)
            ax.fill_betweenx(np.arange(y_lower, y_upper), 0, cluster_silhouette_vals,
                            facecolor=color, edgecolor=color, alpha=0.7)

            ax.text(-0.05, y_lower + 0.5 * size_cluster_i, str(int(label)))
            y_lower = y_upper + 10

        ax.set_title(title)
        ax.set_xlabel('Silhouette Coefficient')
        ax.set_ylabel('Cluster')
        ax.axvline(x=silhouette_avg, color='red', linestyle='--',
                  linewidth=2, label=f'Average: {silhouette_avg:.3f}')
        ax.set_yticks([])
        ax.legend()
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    except Exception as e:
        print(f"Warning: Error creating silhouette plot: {e}")


def plot_elbow_curve(k_values, inertias, title='Elbow Method', save_path=None):
    """
    Plot elbow curve for K-Means optimal k selection.

    Parameters:
        k_values: list - number of clusters tested
        inertias: list - within-cluster sum of squares for each k
        title: str
        save_path: str (optional) - path to save the plot
    """
    plt.figure(figsize=(8, 6))
    plt.plot(k_values, inertias, marker='o', linestyle='-', linewidth=2, markersize=8)
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Within-Cluster Sum of Squares (Inertia)')
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_bic_aic_curve(n_components_list, bic_values, aic_values, title='GMM Model Selection', save_path=None):
    """
    Plot BIC/AIC curves for Gaussian Mixture Model selection.

    Parameters:
        n_components_list: list - number of components tested
        bic_values: list - BIC values for each n_components
        aic_values: list - AIC values for each n_components
        title: str
        save_path: str (optional) - path to save the plot
    """
    plt.figure(figsize=(8, 6))
    plt.plot(n_components_list, bic_values, marker='o', linestyle='-',
            linewidth=2, markersize=8, label='BIC')
    plt.plot(n_components_list, aic_values, marker='s', linestyle='--',
            linewidth=2, markersize=8, label='AIC')
    plt.xlabel('Number of Components')
    plt.ylabel('Information Criterion')
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
