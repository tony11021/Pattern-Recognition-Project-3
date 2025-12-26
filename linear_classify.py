# main.py (pseudo)
import numpy as np
from classifier import NaiveBayes, kNN, parzen_window
from evaluation import utils, metrics, plot, crossval
from datasets import loader
import sys

if len(sys.argv) != 4:
    print("Usage: python main.py <dataset_selection> <imbalance_handling> <classifier_selection>")
    print("dataset_selection: 0: iris, 1: wine, 2: wine_quality, 3: credit_card")
    print("imbalance_handling: 0: none, 1: oversample minority, 2: undersample majority")
    print("classifier_selection: 0: GaussianNB, 1: kNN, 2: ParzenWindow")
    sys.exit(1)

dataset_selection = int(sys.argv[1])  # 0: iris, 1: wine, 2: wine_quality, 3: credit_card
imbalance_handling = int(sys.argv[2])  # 0: none, 1: oversample minority, 2: undersample majority
classifier_selection = int(sys.argv[3])  # 0: GaussianNB, 1: kNN, 2: ParzenWindow
k = 5 # for k-fold cross-validation
seed = 42
datasets = {
    'iris' : 'datasets/iris/iris.data',
    'wine' : 'datasets/wine/wine.data',
    'wine_quality' : 'datasets/wine+quality/winequality-white.csv',
    'credit_card' : 'datasets/default+of+credit+card+clients/default of credit card clients.csv',
}
curve_name = ''

# 1. load dataset (e.g., iris)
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
print("Dataset loaded: ", X.shape, y.shape)
print("Classes: ", np.unique(y))
#print("First 5 samples:\n", X[:5], y[:5])
"""
if mapping:
    print("Class mapping: ", mapping)
"""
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

# 2. k-fold cross-validation split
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
    # 5. clf = GaussianNB(); clf.train(X_train, y_train)
    if classifier_selection == 0:
        clf = NaiveBayes.GaussianNB()
    elif classifier_selection == 1:
        clf = kNN.KNNClassifier(k=5)
    elif classifier_selection == 2:
        clf = parzen_window.ParzenWindowClassifier(h=1.0)
    clf.train(X_train, y_train)
    # 6. test
    preds, scores = clf.test(X_test)
    all_preds.extend(preds)
    all_scores.extend(scores)
    all_true.extend(y_test)
    # 7. confusion matrix
    cm = metrics.compute_confusion(y_test, preds)
    conf_total = cm if conf_total is None else conf_total + cm

print("Overall Confusion Matrix:\n", conf_total)

y_true_all = np.array(all_true)
y_pred_all = np.array(all_preds)
scores_all = np.array(all_scores)
# 8. fpr,tpr,auc = metrics.compute_roc_auc(y_test_binary, scores_for_pos)
# 9. save/plot results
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
                            title=curve_name, save_path=curve_name+'.png')
    print("Multi-class ROC curve saved as '%s'." % curve_name+'.png')

else:
    # binary classification
    fpr, tpr, roc_auc = metrics.compute_roc_auc(y_true_all, scores_all[:, 1], pos_label=1)
    print("auc: %.4f" % roc_auc)
    plot.plot_roc_curve(fpr, tpr, roc_auc, title=curve_name, save_path=curve_name+'.png')
    print("ROC curve saved as '%s'." % curve_name+'.png')
