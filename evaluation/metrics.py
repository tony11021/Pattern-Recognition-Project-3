# evaluation/metrics.py
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score, f1_score, precision_score, recall_score

def compute_confusion(y_true, y_pred, labels=None):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return cm

def accuracy(y_true, y_pred):
    return accuracy_score(y_true, y_pred)

def precision_recall_f1(y_true, y_pred, average='macro'):
    precision = precision_score(y_true, y_pred, average=average)
    recall = recall_score(y_true, y_pred, average=average)
    f1 = f1_score(y_true, y_pred, average=average)
    return precision, recall, f1

def compute_basic_scores(y_true, y_pred):
    precision, recall, f1 = precision_recall_f1(y_true, y_pred, average='macro')
    return {
        'accuracy': accuracy(y_true, y_pred),
        'f1': f1,
        'precision_macro': precision,
        'recall_macro': recall,
    }

def compute_roc_auc(y_true, scores, pos_label=1):
    # scores: can be shape (n_samples,) for binary-prob or (n_samples, n_classes) for class scores
    # for binary we assume scores are positive-class scores
    fpr, tpr, thresholds = roc_curve(y_true, scores, pos_label=pos_label)
    return fpr, tpr, auc(fpr, tpr)

def compute_multiclass_metrics(y_true, y_pred, scores=None, classes=None):
    """
    Compute multi-class evaluation metrics using One-vs-All strategy.
    Supports macro/micro average and per-class ROC curve data.
    """
    if classes is None:
        classes = np.unique(y_true)
    n_classes = len(classes)

    # --- Confusion-based metrics ---
    TP = np.zeros(n_classes)
    FP = np.zeros(n_classes)
    FN = np.zeros(n_classes)

    for i, c in enumerate(classes):
        TP[i] = np.sum((y_true == c) & (y_pred == c))
        FP[i] = np.sum((y_true != c) & (y_pred == c))
        FN[i] = np.sum((y_true == c) & (y_pred != c))

    eps = 1e-9
    precision_per_class = TP / (TP + FP + eps)
    recall_per_class = TP / (TP + FN + eps)
    f1_per_class = 2 * precision_per_class * recall_per_class / (precision_per_class + recall_per_class + eps)

    macro_precision = np.mean(precision_per_class)
    macro_recall = np.mean(recall_per_class)
    macro_f1 = np.mean(f1_per_class)

    TP_sum = np.sum(TP)
    FP_sum = np.sum(FP)
    FN_sum = np.sum(FN)

    micro_precision = TP_sum / (TP_sum + FP_sum + eps)
    micro_recall = TP_sum / (TP_sum + FN_sum + eps)
    micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall + eps)

    results = {
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "per_class": {
            c: {"precision": precision_per_class[i], "recall": recall_per_class[i], "f1": f1_per_class[i]}
            for i, c in enumerate(classes)
        },
    }

    # --- ROC / AUC (One-vs-All) ---
    if scores is not None:
        roc_data = {}
        aucs = []

        for i, c in enumerate(classes):
            y_true_bin = (y_true == c).astype(int)
            fpr, tpr, _ = roc_curve(y_true_bin, scores[:, i])
            roc_auc = auc(fpr, tpr)
            aucs.append(roc_auc)
            roc_data[c] = {"fpr": fpr, "tpr": tpr, "auc": roc_auc}

        # Macro-average AUC
        results["macro_auc"] = np.mean(aucs)

        # Micro-average AUC
        y_true_bin = np.zeros_like(scores)
        for i, c in enumerate(classes):
            y_true_bin[:, i] = (y_true == c).astype(int)
        fpr_micro, tpr_micro, _ = roc_curve(y_true_bin.ravel(), scores.ravel())
        results["micro_auc"] = auc(fpr_micro, tpr_micro)
        roc_data["micro"] = {"fpr": fpr_micro, "tpr": tpr_micro, "auc": results["micro_auc"]}

        results["roc_data"] = roc_data

    return results

def compute_separability(X, y):
    classes = np.unique(y)
    mean_overall = np.mean(X, axis=0)
    n_features = X.shape[1]
    S_W = np.zeros((n_features, n_features))
    S_B = np.zeros((n_features, n_features))

    for c in classes:
        X_c = X[y == c]
        mean_c = np.mean(X_c, axis=0)
        S_W += (X_c - mean_c).T @ (X_c - mean_c)
        n_c = X_c.shape[0]
        mean_diff = (mean_c - mean_overall).reshape(n_features, 1)
        S_B += n_c * (mean_diff @ mean_diff.T)

    return np.trace(S_B) / np.trace(S_W)
