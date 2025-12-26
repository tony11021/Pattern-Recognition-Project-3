import numpy as np
import os
import sys
from clustering import (
    KMeansClusterer, MiniBatchKMeansClusterer,
    HierarchicalClusterer, DBSCANClusterer,
    GMMClusterer, SpectralClusterer
)
from clustering.metrics import compute_internal_metrics, compute_external_metrics
from clustering.visualization import (
    plot_clusters_2d, plot_clusters_3d, plot_high_dim_clusters,
    plot_dendrogram, plot_silhouette, plot_elbow_curve, plot_bic_aic_curve
)
from clustering.synthetic_data import (
    generate_blobs_2d, generate_blobs_3d, generate_moons,
    generate_circles, generate_anisotropic_blobs
)
from datasets import loader

# Configuration
RANDOM_STATE = 42
RESULTS_DIR = 'clustering_results'
VIS_DIR = os.path.join(RESULTS_DIR, 'visualizations')
METRICS_DIR = os.path.join(RESULTS_DIR, 'metrics')

# Dataset paths
DATASETS = {
    'iris': 'datasets/iris/iris.data',
    'wine': 'datasets/wine/wine.data',
    'wine_quality': 'datasets/wine+quality/winequality-white.csv',
}

def setup_directories():
    """Create output directories if they don't exist"""
    os.makedirs(VIS_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)

    # Create subdirectories for each dataset
    all_datasets = list(DATASETS.keys()) + [
        'synthetic_blobs_2d', 'synthetic_blobs_3d',
        'synthetic_moons', 'synthetic_circles', 'synthetic_anisotropic'
    ]
    for dataset_name in all_datasets:
        os.makedirs(os.path.join(VIS_DIR, dataset_name), exist_ok=True)

def load_real_dataset(dataset_name):
    """Load real dataset with standardization"""
    print(f"\nLoading dataset: {dataset_name}")

    if dataset_name == 'iris':
        X, y, mapping = loader.load_dataset(DATASETS['iris'], return_mapping=True)
    elif dataset_name == 'wine':
        X, y, mapping = loader.load_dataset(DATASETS['wine'], target_index=0)
        y = y - 1  # Zero-index classes
    elif dataset_name == 'wine_quality':
        X, y, mapping = loader.load_dataset(DATASETS['wine_quality'], delimiter=';')
        y = (y >= 6).astype(int)  # Binary: good/bad quality
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Standardize features (zero mean, unit variance)
    X_standardized = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-9)

    print(f"  Shape: {X.shape}, Classes: {len(np.unique(y))}")
    return X_standardized, y, mapping

def run_kmeans_experiments(X, y, dataset_name, has_ground_truth=True):
    """Run comprehensive K-Means experiments"""
    print(f"\n{'='*60}")
    print(f"K-Means Experiments on {dataset_name}")
    print(f"{'='*60}")

    results = []
    k_values = [2, 3, 4, 5, 6, 8]
    inertias = []

    # Elbow method: try different k values
    for k in k_values:
        print(f"\n  Testing K-Means with k={k}...")
        clusterer = KMeansClusterer(n_clusters=k, random_state=RANDOM_STATE)
        clusterer.fit(X)
        inertias.append(clusterer.inertia_)

        # Compute metrics
        internal = compute_internal_metrics(X, clusterer.labels_)
        result = {
            'algorithm': 'K-Means',
            'n_clusters': k,
            **internal
        }

        if has_ground_truth:
            external = compute_external_metrics(y, clusterer.labels_)
            result.update(external)
            print(f"    Silhouette: {internal['silhouette_score']:.3f}, ARI: {external['adjusted_rand_index']:.3f}")
        else:
            print(f"    Silhouette: {internal['silhouette_score']:.3f}")

        results.append(result)

    # Plot elbow curve
    elbow_path = os.path.join(VIS_DIR, dataset_name, 'kmeans_elbow.png')
    plot_elbow_curve(k_values, inertias,
                    title=f'{dataset_name} - K-Means Elbow Method',
                    save_path=elbow_path)
    print(f"  Saved elbow curve to {elbow_path}")

    # Best k based on silhouette score
    best_idx = np.argmax([r['silhouette_score'] for r in results])
    best_k = results[best_idx]['n_clusters']

    # Final clustering with best k
    print(f"\n  Final K-Means with k={best_k}...")
    clusterer = KMeansClusterer(n_clusters=best_k, random_state=RANDOM_STATE)
    clusterer.fit(X)

    # Visualizations
    if X.shape[1] == 2:
        clusters_path = os.path.join(VIS_DIR, dataset_name, f'kmeans_k{best_k}_clusters.png')
        plot_clusters_2d(X, clusterer.labels_, centers=clusterer.cluster_centers_,
                        title=f'{dataset_name} - K-Means (k={best_k})',
                        save_path=clusters_path)
    elif X.shape[1] == 3:
        clusters_path = os.path.join(VIS_DIR, dataset_name, f'kmeans_k{best_k}_clusters_3d.png')
        plot_clusters_3d(X, clusterer.labels_,
                        title=f'{dataset_name} - K-Means (k={best_k})',
                        save_path=clusters_path)
    else:
        clusters_path = os.path.join(VIS_DIR, dataset_name, f'kmeans_k{best_k}_clusters_pca.png')
        plot_high_dim_clusters(X, clusterer.labels_,
                             title=f'{dataset_name} - K-Means (k={best_k}, PCA)',
                             save_path=clusters_path)

    silhouette_path = os.path.join(VIS_DIR, dataset_name, f'kmeans_k{best_k}_silhouette.png')
    plot_silhouette(X, clusterer.labels_,
                   title=f'{dataset_name} - K-Means Silhouette (k={best_k})',
                   save_path=silhouette_path)

    return results

def run_hierarchical_experiments(X, y, dataset_name, has_ground_truth=True):
    """Run hierarchical clustering with different linkages"""
    print(f"\n{'='*60}")
    print(f"Hierarchical Clustering on {dataset_name}")
    print(f"{'='*60}")

    results = []
    linkages = ['single', 'complete', 'average', 'ward']
    n_clusters = len(np.unique(y)) if has_ground_truth else 3

    for linkage in linkages:
        print(f"\n  Testing Hierarchical with linkage={linkage}...")
        clusterer = HierarchicalClusterer(n_clusters=n_clusters, linkage=linkage)
        clusterer.fit(X)

        # Metrics
        internal = compute_internal_metrics(X, clusterer.labels_)
        result = {
            'algorithm': f'Hierarchical-{linkage}',
            'n_clusters': n_clusters,
            **internal
        }

        if has_ground_truth:
            external = compute_external_metrics(y, clusterer.labels_)
            result.update(external)
            print(f"    Silhouette: {internal['silhouette_score']:.3f}, ARI: {external['adjusted_rand_index']:.3f}")
        else:
            print(f"    Silhouette: {internal['silhouette_score']:.3f}")

        results.append(result)

        # Dendrogram (limit size for large datasets)
        if X.shape[0] <= 1000:
            dendrogram_path = os.path.join(VIS_DIR, dataset_name,
                                          f'hierarchical_{linkage}_dendrogram.png')
            plot_dendrogram(clusterer.linkage_matrix_,
                           title=f'{dataset_name} - Hierarchical ({linkage})',
                           save_path=dendrogram_path)

        # Cluster visualization (best linkage only)
        if linkage == 'ward':
            if X.shape[1] == 2:
                clusters_path = os.path.join(VIS_DIR, dataset_name,
                                            f'hierarchical_{linkage}_clusters.png')
                plot_clusters_2d(X, clusterer.labels_,
                               title=f'{dataset_name} - Hierarchical ({linkage})',
                               save_path=clusters_path)
            else:
                clusters_path = os.path.join(VIS_DIR, dataset_name,
                                            f'hierarchical_{linkage}_clusters_pca.png')
                plot_high_dim_clusters(X, clusterer.labels_,
                                     title=f'{dataset_name} - Hierarchical ({linkage}, PCA)',
                                     save_path=clusters_path)

    return results

def run_dbscan_experiments(X, y, dataset_name, has_ground_truth=True):
    """Run DBSCAN with different eps values"""
    print(f"\n{'='*60}")
    print(f"DBSCAN on {dataset_name}")
    print(f"{'='*60}")

    results = []
    eps_values = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5]
    min_samples = 5

    for eps in eps_values:
        print(f"\n  Testing DBSCAN with eps={eps}...")
        clusterer = DBSCANClusterer(eps=eps, min_samples=min_samples)
        clusterer.fit(X)

        n_noise = np.sum(clusterer.labels_ == -1)
        print(f"    Clusters found: {clusterer.n_clusters_}, Noise points: {n_noise}")

        # Only compute metrics if we have valid clusters
        if clusterer.n_clusters_ > 1:
            # Filter out noise for metric computation
            mask = clusterer.labels_ != -1
            X_filtered = X[mask]
            labels_filtered = clusterer.labels_[mask]

            internal = compute_internal_metrics(X_filtered, labels_filtered)
            result = {
                'algorithm': 'DBSCAN',
                'eps': eps,
                'n_clusters': clusterer.n_clusters_,
                'n_noise': n_noise,
                **internal
            }

            if has_ground_truth:
                y_filtered = y[mask]
                external = compute_external_metrics(y_filtered, labels_filtered)
                result.update(external)
                print(f"    Silhouette: {internal['silhouette_score']:.3f}, ARI: {external['adjusted_rand_index']:.3f}")
            else:
                print(f"    Silhouette: {internal['silhouette_score']:.3f}")

            results.append(result)
        else:
            print(f"    Skipping (insufficient clusters)")

        # Visualization (for 2D data)
        if X.shape[1] == 2:
            clusters_path = os.path.join(VIS_DIR, dataset_name,
                                        f'dbscan_eps{eps}_clusters.png')
            plot_clusters_2d(X, clusterer.labels_,
                           title=f'{dataset_name} - DBSCAN (eps={eps})',
                           save_path=clusters_path)

    return results

def run_gmm_experiments(X, y, dataset_name, has_ground_truth=True):
    """Run GMM with different covariance types"""
    print(f"\n{'='*60}")
    print(f"Gaussian Mixture Model on {dataset_name}")
    print(f"{'='*60}")

    results = []
    n_components = len(np.unique(y)) if has_ground_truth else 3
    covariance_types = ['full', 'tied', 'diag', 'spherical']

    bic_values = []
    aic_values = []

    for cov_type in covariance_types:
        print(f"\n  Testing GMM with covariance_type={cov_type}...")
        clusterer = GMMClusterer(n_components=n_components,
                                covariance_type=cov_type,
                                random_state=RANDOM_STATE)
        clusterer.fit(X)

        internal = compute_internal_metrics(X, clusterer.labels_)
        result = {
            'algorithm': f'GMM-{cov_type}',
            'n_components': n_components,
            'BIC': clusterer.bic_,
            'AIC': clusterer.aic_,
            **internal
        }

        if has_ground_truth:
            external = compute_external_metrics(y, clusterer.labels_)
            result.update(external)

        results.append(result)
        bic_values.append(clusterer.bic_)
        aic_values.append(clusterer.aic_)

        print(f"    BIC: {clusterer.bic_:.2f}, AIC: {clusterer.aic_:.2f}, Silhouette: {internal['silhouette_score']:.3f}")

    # Visualization (best model = lowest BIC)
    best_idx = np.argmin(bic_values)
    best_cov_type = covariance_types[best_idx]

    clusterer = GMMClusterer(n_components=n_components,
                            covariance_type=best_cov_type,
                            random_state=RANDOM_STATE)
    clusterer.fit(X)

    if X.shape[1] == 2:
        clusters_path = os.path.join(VIS_DIR, dataset_name,
                                    f'gmm_{best_cov_type}_clusters.png')
        plot_clusters_2d(X, clusterer.labels_,
                        title=f'{dataset_name} - GMM ({best_cov_type})',
                        save_path=clusters_path)
    else:
        clusters_path = os.path.join(VIS_DIR, dataset_name,
                                    f'gmm_{best_cov_type}_clusters_pca.png')
        plot_high_dim_clusters(X, clusterer.labels_,
                             title=f'{dataset_name} - GMM ({best_cov_type}, PCA)',
                             save_path=clusters_path)

    return results

def run_spectral_experiments(X, y, dataset_name, has_ground_truth=True):
    """Run Spectral Clustering"""
    print(f"\n{'='*60}")
    print(f"Spectral Clustering on {dataset_name}")
    print(f"{'='*60}")

    results = []
    n_clusters = len(np.unique(y)) if has_ground_truth else 3

    print(f"\n  Testing Spectral Clustering with n_clusters={n_clusters}...")
    clusterer = SpectralClusterer(n_clusters=n_clusters,
                                  affinity='rbf',
                                  random_state=RANDOM_STATE)
    clusterer.fit(X)

    internal = compute_internal_metrics(X, clusterer.labels_)
    result = {
        'algorithm': 'Spectral',
        'n_clusters': n_clusters,
        **internal
    }

    if has_ground_truth:
        external = compute_external_metrics(y, clusterer.labels_)
        result.update(external)
        print(f"    Silhouette: {internal['silhouette_score']:.3f}, ARI: {external['adjusted_rand_index']:.3f}")
    else:
        print(f"    Silhouette: {internal['silhouette_score']:.3f}")

    results.append(result)

    # Visualization
    if X.shape[1] == 2:
        clusters_path = os.path.join(VIS_DIR, dataset_name,
                                    f'spectral_clusters.png')
        plot_clusters_2d(X, clusterer.labels_,
                        title=f'{dataset_name} - Spectral Clustering',
                        save_path=clusters_path)
    else:
        clusters_path = os.path.join(VIS_DIR, dataset_name,
                                    f'spectral_clusters_pca.png')
        plot_high_dim_clusters(X, clusterer.labels_,
                             title=f'{dataset_name} - Spectral Clustering (PCA)',
                             save_path=clusters_path)

    return results

def save_results_summary(all_results, filename='clustering_summary.txt'):
    """Save all experiment results to text file"""
    filepath = os.path.join(RESULTS_DIR, filename)
    with open(filepath, 'w') as f:
        f.write("="*80 + "\n")
        f.write("CLUSTERING EXPERIMENTS SUMMARY\n")
        f.write("="*80 + "\n\n")

        for dataset_name, results in all_results.items():
            f.write(f"\n{dataset_name.upper()}\n")
            f.write("-"*80 + "\n")
            for result in results:
                f.write(f"{result}\n")
            f.write("\n")

    print(f"\nResults summary saved to: {filepath}")

def main():
    """Main experiment orchestration"""
    print("\n" + "="*80)
    print("PATTERN RECOGNITION HW3 - CLUSTERING EXPERIMENTS")
    print("="*80)

    setup_directories()
    all_results = {}

    # Real datasets (skip wine_quality for now - it's very large)
    for dataset_name in ['iris', 'wine']:
        print(f"\n\n{'#'*80}")
        print(f"DATASET: {dataset_name.upper()}")
        print(f"{'#'*80}")

        X, y, _ = load_real_dataset(dataset_name)
        dataset_results = []

        dataset_results.extend(run_kmeans_experiments(X, y, dataset_name, has_ground_truth=True))
        dataset_results.extend(run_hierarchical_experiments(X, y, dataset_name, has_ground_truth=True))
        dataset_results.extend(run_dbscan_experiments(X, y, dataset_name, has_ground_truth=True))
        dataset_results.extend(run_gmm_experiments(X, y, dataset_name, has_ground_truth=True))
        dataset_results.extend(run_spectral_experiments(X, y, dataset_name, has_ground_truth=True))

        all_results[dataset_name] = dataset_results

    # Synthetic datasets
    print(f"\n\n{'#'*80}")
    print("SYNTHETIC DATASETS")
    print(f"{'#'*80}")

    synthetic_configs = [
        ('blobs_2d', generate_blobs_2d(n_samples=300, n_centers=3, random_state=RANDOM_STATE)),
        ('blobs_3d', generate_blobs_3d(n_samples=300, n_centers=4, random_state=RANDOM_STATE)),
        ('moons', generate_moons(n_samples=300, noise=0.1, random_state=RANDOM_STATE)),
        ('circles', generate_circles(n_samples=300, noise=0.05, random_state=RANDOM_STATE)),
        ('anisotropic', generate_anisotropic_blobs(n_samples=300, n_centers=3, random_state=RANDOM_STATE)),
    ]

    for synth_name, (X, y) in synthetic_configs:
        dataset_name = f'synthetic_{synth_name}'
        print(f"\n\n{'#'*80}")
        print(f"SYNTHETIC DATASET: {synth_name.upper()}")
        print(f"{'#'*80}")
        print(f"  Shape: {X.shape}, Clusters: {len(np.unique(y))}")

        dataset_results = []
        dataset_results.extend(run_kmeans_experiments(X, y, dataset_name, has_ground_truth=True))
        dataset_results.extend(run_spectral_experiments(X, y, dataset_name, has_ground_truth=True))
        dataset_results.extend(run_dbscan_experiments(X, y, dataset_name, has_ground_truth=True))

        all_results[dataset_name] = dataset_results

    # Save summary
    save_results_summary(all_results)

    print("\n" + "="*80)
    print("ALL EXPERIMENTS COMPLETED!")
    print(f"Visualizations saved to: {VIS_DIR}")
    print(f"Metrics saved to: {METRICS_DIR}")
    print("="*80 + "\n")

if __name__ == '__main__':
    main()
