"""
Automated script to run ALL dimensionality reduction experiments
Compares: Baseline, LDA, PCA, and ISOMAP with different hyperparameters

Tasks Covered:
- Task 1: LDA (linear, supervised)
- Task 2: PCA (linear, unsupervised) with different n_components
- Task 3: ISOMAP (nonlinear, unsupervised) with different n_neighbors and n_components
"""
import subprocess
import sys

# Experiment configurations
experiments = [
    # Format: (dataset_name, dataset_id, pca_n_components_list, isomap_configs, classifiers)
    # isomap_configs: list of (n_components, n_neighbors) tuples
    (
        "Iris",
        0,
        [1, 2, 3, 4],  # PCA n_components to test
        [(2, 5), (2, 10), (2, 15), (3, 10)],  # ISOMAP (n_components, n_neighbors)
        [0, 1, 2]  # All 3 classifiers
    ),
    (
        "Wine_quality",
        2,
        [1, 2, 3, 5, 10],  # PCA n_components to test
        [(2, 5), (2, 10), (2, 15), (3, 10), (5, 10)],  # ISOMAP configs
        [0, 1, 2]  # All 3 classifiers
    ),
]

def modify_main_py(dim_reduction, pca_n_comp=2, lda_n_comp=1, isomap_n_comp=2, isomap_n_neigh=10):
    """Modify main.py to set the dimensionality reduction parameters"""
    with open('main.py', 'r', encoding='utf-8') as f:
        lines = f.readlines()

    with open('main.py', 'w', encoding='utf-8') as f:
        for line in lines:
            if line.startswith('dim_reduction_method = '):
                f.write(f"dim_reduction_method = '{dim_reduction}'  # Auto-modified by run_experiments.py\n")
            elif line.startswith('pca_n_components = '):
                f.write(f"pca_n_components = {pca_n_comp}  # Auto-modified by run_experiments.py\n")
            elif line.startswith('lda_n_components = '):
                f.write(f"lda_n_components = {lda_n_comp}  # Auto-modified by run_experiments.py\n")
            elif line.startswith('isomap_n_neighbors = '):
                f.write(f"isomap_n_neighbors = {isomap_n_neigh}  # Auto-modified by run_experiments.py\n")
            elif line.startswith('isomap_n_components = '):
                f.write(f"isomap_n_components = {isomap_n_comp}  # Auto-modified by run_experiments.py\n")
            else:
                f.write(line)

def run_experiment(dataset_id, classifier_id, dim_reduction, pca_n_comp=2, lda_n_comp=1,
                   isomap_n_comp=2, isomap_n_neigh=10):
    """Run a single experiment"""
    modify_main_py(
        dim_reduction,
        pca_n_comp=pca_n_comp,
        lda_n_comp=lda_n_comp,
        isomap_n_comp=isomap_n_comp,
        isomap_n_neigh=isomap_n_neigh
    )

    # Run main.py
    result = subprocess.run(
        [sys.executable, 'main.py', str(dataset_id), '0', str(classifier_id)],
        capture_output=True,
        text=True,
        cwd='.'
    )

    return result.stdout, result.stderr

def extract_metrics(output):
    """Extract key metrics from experiment output"""
    lines = output.split('\n')
    metrics = {
        'variance_explained': None,
        'separability_before': None,
        'separability_after': None,
        'reconstruction_error': None,  # For ISOMAP
        'micro_auc': None,
        'macro_f1': None
    }

    for line in lines:
        if 'explaining' in line and '%' in line:
            # Extract variance explained (PCA)
            parts = line.split('explaining')[1].strip()
            variance = parts.split('%')[0].strip()
            metrics['variance_explained'] = variance
        elif 'Reconstruction error:' in line:
            # Extract reconstruction error (ISOMAP)
            parts = line.split('Reconstruction error:')[1].strip()
            metrics['reconstruction_error'] = parts
        elif 'Separability before:' in line:
            parts = line.split('before:')[1].split(',')[0].strip()
            metrics['separability_before'] = parts
            parts = line.split('after:')[1].strip()
            metrics['separability_after'] = parts
        elif line.startswith('AUC:'):
            metrics['micro_auc'] = line.split(':')[1].strip()
        elif 'macro' in line.lower() and 'f1:' in line:
            parts = line.split('f1:')[1].strip()
            metrics['macro_f1'] = parts

    return metrics

def main():
    classifier_names = {0: 'GaussianNB', 1: 'kNN', 2: 'ParzenWindow'}

    print("="*80)
    print("COMPREHENSIVE DIMENSIONALITY REDUCTION EXPERIMENT SUITE")
    print("="*80)
    print("\nThis will run experiments comparing:")
    print("  - Baseline (no dimensionality reduction)")
    print("  - Task 1: LDA (linear, supervised)")
    print("  - Task 2: PCA (linear, unsupervised) with different n_components")
    print("  - Task 3: ISOMAP (nonlinear, unsupervised) with different n_neighbors and n_components\n")

    # Create results summary file
    with open('all_experiments_results.txt', 'w', encoding='utf-8') as summary:
        summary.write("Comprehensive Dimensionality Reduction Experiment Results\n")
        summary.write("="*80 + "\n")
        summary.write("Tasks: LDA (Task 1), PCA (Task 2), ISOMAP (Task 3)\n")
        summary.write("="*80 + "\n\n")

        for dataset_name, dataset_id, pca_n_components_list, isomap_configs, classifiers in experiments:
            print(f"\n{'='*80}")
            print(f"Dataset: {dataset_name}")
            print(f"{'='*80}")
            summary.write(f"\n{'='*80}\n")
            summary.write(f"Dataset: {dataset_name}\n")
            summary.write(f"{'='*80}\n\n")

            for classifier_id in classifiers:
                classifier_name = classifier_names[classifier_id]
                print(f"\n  Classifier: {classifier_name}")
                summary.write(f"\nClassifier: {classifier_name}\n")
                summary.write("-"*80 + "\n")

                # ============= BASELINE =============
                print(f"    Running: Baseline (no reduction)...")
                stdout, stderr = run_experiment(dataset_id, classifier_id, 'none')
                metrics = extract_metrics(stdout)
                summary.write(f"  Baseline (no reduction):\n")
                summary.write(f"    AUC={metrics['micro_auc']}\n")

                # ============= TASK 1: LDA =============
                print(f"    Running: LDA (Task 1)...")
                stdout, stderr = run_experiment(dataset_id, classifier_id, 'lda', lda_n_comp=1)
                metrics = extract_metrics(stdout)
                summary.write(f"\n  Task 1 - LDA (n_components=1):\n")
                summary.write(f"    AUC={metrics['micro_auc']}, ")
                summary.write(f"J_before={metrics['separability_before']}, ")
                summary.write(f"J_after={metrics['separability_after']}\n")

                # ============= TASK 2: PCA =============
                summary.write(f"\n  Task 2 - PCA (varying n_components):\n")
                for n_comp in pca_n_components_list:
                    print(f"    Running: PCA with n_components={n_comp}...")
                    stdout, stderr = run_experiment(dataset_id, classifier_id, 'pca', pca_n_comp=n_comp)
                    metrics = extract_metrics(stdout)

                    summary.write(f"    PCA (n={n_comp}): ")
                    if metrics['variance_explained']:
                        summary.write(f"Variance={metrics['variance_explained']}%, ")
                    summary.write(f"AUC={metrics['micro_auc']}, ")
                    summary.write(f"J_before={metrics['separability_before']}, ")
                    summary.write(f"J_after={metrics['separability_after']}\n")

                # ============= TASK 3: ISOMAP =============
                summary.write(f"\n  Task 3 - ISOMAP (varying n_components and n_neighbors):\n")
                for n_comp, n_neigh in isomap_configs:
                    print(f"    Running: ISOMAP with n_components={n_comp}, n_neighbors={n_neigh}...")
                    stdout, stderr = run_experiment(
                        dataset_id, classifier_id, 'isomap',
                        isomap_n_comp=n_comp,
                        isomap_n_neigh=n_neigh
                    )
                    metrics = extract_metrics(stdout)

                    summary.write(f"    ISOMAP (n={n_comp}, k={n_neigh}): ")
                    if metrics['reconstruction_error']:
                        summary.write(f"ReconErr={metrics['reconstruction_error']}, ")
                    summary.write(f"AUC={metrics['micro_auc']}, ")
                    summary.write(f"J_before={metrics['separability_before']}, ")
                    summary.write(f"J_after={metrics['separability_after']}\n")

                summary.write("\n")

    print("\n" + "="*80)
    print("All experiments completed!")
    print("Results saved to: all_experiments_results.txt")
    print("ROC curves saved to: result/")
    print("="*80)

if __name__ == '__main__':
    main()
