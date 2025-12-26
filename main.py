# main.py
import numpy as np
from classifier import NaiveBayes, kNN, parzen_window
from evaluation import utils, metrics, plot, crossval
from datasets import loader
from dim_reduction import lda, pca, isomap
import sys

k = 5 # for k-fold cross-validation
seed = 42
datasets = {
    'iris' : 'datasets/iris/iris.data',
    'wine' : 'datasets/wine/wine.data',
    'wine_quality' : 'datasets/wine+quality/winequality-white.csv',
    'credit_card' : 'datasets/default+of+credit+card+clients/default of credit card clients.csv',
}
result_path="result/"

# Dimensionality Reduction Configuration
# dim_reduction_method: 'none', 'lda', 'pca', or 'isomap'
dim_reduction_method = 'isomap'  # Auto-modified by run_experiments.py
pca_n_components = 2  # Auto-modified by run_experiments.py
lda_n_components = 1  # Auto-modified by run_experiments.py
isomap_n_neighbors = 10  # Auto-modified by run_experiments.py
isomap_n_components = 2  # Auto-modified by run_experiments.py

def load_dataset(dataset_selection):
    # multiple class
    if dataset_selection == 0:
        X, y, mapping = loader.load_dataset(datasets['iris'], return_mapping=True)
        curve_name = 'iris'
    elif dataset_selection == 1:
        X, y, mapping = loader.load_dataset(datasets['wine'], target_index=0)
        orig_y = np.asarray(y).astype(int)
        y = orig_y - 1  # make classes start from 0
        curve_name = 'wine'
    # binary class
    elif dataset_selection == 2:
        X, y, mapping = loader.load_dataset(datasets['wine_quality'], delimiter=';')
        orig_y = np.asarray(y).astype(int)
        y = (orig_y >= 6).astype(int)
        mapping = {int(v): int(v >= 6) for v in np.unique(orig_y)}
        curve_name = 'wine_quality'
    elif dataset_selection == 3:
        X, y, mapping = loader.load_dataset(datasets['credit_card'])
        curve_name = 'credit_card'
    else:
        raise ValueError("Invalid dataset selection")
    
    if imbalance_handling == 1:
        curve_name += '_oversample'
    elif imbalance_handling == 2:
        curve_name += '_undersample'

    if classifier_selection == 0:
        curve_name += '_GaussianNB'
    elif classifier_selection == 1:
        curve_name += '_kNN'
    elif classifier_selection == 2:
        curve_name += '_ParzenWindow'

    return X, y, mapping, curve_name

def k_fold(X, y, k, seed):
    folds = crossval.stratified_k_fold(X, y, k=k, seed=seed)

    all_preds = []
    all_scores = []
    all_true = []

    conf_total = None

    for i, (X_train, y_train, X_test, y_test) in enumerate(folds):
        print(f"\n=== Fold {i+1}/{k} ===")
        # 3. preprocess (numeric, remove NaN, standardize)
        X_train, X_test = utils.standardize(X_train, X_test)
        # 4. handle imbalance if needed
        if( imbalance_handling == 1):
            X_train, y_train = utils.random_oversample(X_train, y_train)
        elif( imbalance_handling == 2):
            X_train, y_train = utils.random_undersample(X_train, y_train)

        # 5. Apply dimensionality reduction if specified
        if dim_reduction_method == 'lda':
            J_before = metrics.compute_separability(X_train, y_train)

            LDA = lda.LDA(n_components=lda_n_components)
            LDA.fit(X_train, y_train)
            X_train = LDA.transform(X_train)
            X_test = LDA.transform(X_test)

            J_after = metrics.compute_separability(X_train, y_train)
            print(f"LDA: Separability before: {J_before:.4f}, after: {J_after:.4f}")

        elif dim_reduction_method == 'pca':
            J_before = metrics.compute_separability(X_train, y_train)

            PCA = pca.PCA(n_components=pca_n_components)
            PCA.fit(X_train)
            X_train_transformed = PCA.transform(X_train)
            X_test_transformed = PCA.transform(X_test)

            # Print variance information (only for first fold)
            if i == 0:
                cumulative_var = PCA.get_cumulative_variance_ratio()
                explained_var = PCA.get_explained_variance_ratio()
                print(f"PCA: Retained {pca_n_components} components, "
                      f"explaining {cumulative_var[pca_n_components-1]*100:.2f}% of variance")
                print(f"Variance per component: ", end="")
                for j in range(pca_n_components):
                    print(f"PC{j+1}={explained_var[j]*100:.1f}% ", end="")
                print()

            X_train = X_train_transformed
            X_test = X_test_transformed

            J_after = metrics.compute_separability(X_train, y_train)
            print(f"PCA: Separability before: {J_before:.4f}, after: {J_after:.4f}")

        elif dim_reduction_method == 'isomap':
            J_before = metrics.compute_separability(X_train, y_train)

            ISOMAP = isomap.ISOMAP(
                n_neighbors=isomap_n_neighbors,
                n_components=isomap_n_components
            )
            ISOMAP.fit(X_train)  # Note: doesn't use y_train (unsupervised like PCA)
            X_train_transformed = ISOMAP.transform(X_train)
            X_test_transformed = ISOMAP.transform(X_test)

            # Print ISOMAP information (only for first fold)
            if i == 0:
                recon_error = ISOMAP.get_reconstruction_error()
                print(f"ISOMAP: n_neighbors={isomap_n_neighbors}, n_components={isomap_n_components}")
                print(f"ISOMAP: Reconstruction error: {recon_error:.4f}")

            X_train = X_train_transformed
            X_test = X_test_transformed

            J_after = metrics.compute_separability(X_train, y_train)
            print(f"ISOMAP: Separability before: {J_before:.4f}, after: {J_after:.4f}")

        # 6. clf = GaussianNB(); clf.train(X_train, y_train)
        if classifier_selection == 0:
            clf = NaiveBayes.GaussianNB()
        elif classifier_selection == 1:
            clf = kNN.KNNClassifier(k=5)
        elif classifier_selection == 2:
            clf = parzen_window.ParzenWindowClassifier(h=1.0)
        clf.train(X_train, y_train)
        # 7. test
        preds, scores = clf.test(X_test)
        all_preds.extend(preds)
        all_scores.extend(scores)
        all_true.extend(y_test)
        # 8. confusion matrix
        cm = metrics.compute_confusion(y_test, preds)
        conf_total = cm if conf_total is None else conf_total + cm

    print("Overall Confusion Matrix:\n", conf_total)

    y_true_all = np.array(all_true)
    y_pred_all = np.array(all_preds)
    scores_all = np.array(all_scores)

    return y_true_all, y_pred_all, scores_all, conf_total

def result_plot(dataset_selection, y, y_true_all, y_pred_all, scores_all, curve_name):
    if dataset_selection in [0, 1]:
        # multi-class to binary for ROC AUC
        n_classes = len(np.unique(y))
        results = metrics.compute_multiclass_metrics(y_true_all, y_pred_all, scores=scores_all, classes=np.arange(n_classes))
        #print("Multi-class Metrics:\n", results)
        print("micro:")
        print("precision: %.4f, recall: %.4f, f1: %.4f" % (
            results['micro_precision'], results['micro_recall'], results['micro_f1']
        ))
        print("AUC: %.4f" % results['micro_auc'])
        print("macro:")
        print("precision: %.4f, recall: %.4f, f1: %.4f" % (
            results['macro_precision'], results['macro_recall'], results['macro_f1']
        ))
        for c in range(n_classes):
            print(f"Class {c}: AUC: {results['roc_data'][c]['auc']:.4f}, ")
        plot.plot_multiclass_roc(results['roc_data'], classes=np.arange(n_classes),
                                title=curve_name, save_path=result_path+curve_name+'.png')
        print("Multi-class ROC curve saved as '%s'." % (result_path+curve_name+'.png'))

    else:
        # binary classification
        fpr, tpr, roc_auc = metrics.compute_roc_auc(y_true_all, scores_all[:, 1], pos_label=1)
        print("AUC: %.4f" % roc_auc)
        plot.plot_roc_curve(fpr, tpr, roc_auc, title=curve_name, save_path= result_path+curve_name+'.png')
        print("ROC curve saved as '%s'." % (result_path+curve_name+'.png'))    

def print_usage():
    print("Usage: python main.py <dataset_selection> <imbalance_handling> <classifier_selection>")
    print("dataset_selection: 0: iris, 1: wine, 2: wine_quality, 3: credit_card")
    print("imbalance_handling: 0: none, 1: oversample minority, 2: undersample majority")
    print("classifier_selection: 0: GaussianNB, 1: kNN, 2: ParzenWindow")

def main(dataset_selection=0, imbalance_handling=0, classifier_selection=0):
    curve_name = ''
    # 1. load dataset (e.g., iris)
    X, y, mapping, curve_name = load_dataset(dataset_selection)

    # Add dimensionality reduction method to curve name
    if dim_reduction_method == 'lda':
        curve_name += f'_lda{lda_n_components}'
    elif dim_reduction_method == 'pca':
        curve_name += f'_pca{pca_n_components}'
    elif dim_reduction_method == 'isomap':
        curve_name += f'_isomap{isomap_n_components}_k{isomap_n_neighbors}'

    # 2. k-fold cross-validation split
    y_true_all, y_pred_all, scores_all, conf_total = k_fold(X, y, k=k, seed=seed)

    result_plot(dataset_selection, y, y_true_all, y_pred_all, scores_all, curve_name)

if __name__ == '__main__':
    """if len(sys.argv) != 4:
        print_usage()
        sys.exit(1)"""
    dataset_selection = 0
    imbalance_handling = 0
    classifier_selection = 0
    if len(sys.argv) == 4:
        dataset_selection = int(sys.argv[1])  # 0: iris, 1: wine, 2: wine_quality, 3: credit_card
        imbalance_handling = int(sys.argv[2])  # 0: none, 1: oversample minority, 2: undersample majority
        classifier_selection = int(sys.argv[3])  # 0: GaussianNB, 1: kNN, 2: ParzenWindow
    main(dataset_selection, imbalance_handling, classifier_selection)
    