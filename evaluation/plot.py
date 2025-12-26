import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import numpy as np

def plot_roc_curve(fpr, tpr, roc_auc, title='ROC Curve', save_path='roc_curve.png'):
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.savefig(save_path)
    plt.close()
    print(f"ROC curve saved to {save_path}")

def plot_multiclass_roc(roc_data, classes, title="Multi-class ROC Curve", save_path="roc_multiclass.png"):
    """
    Plot per-class ROC curves along with micro/macro average.
    Parameters:
        roc_data: dict (from compute_multiclass_metrics)
        classes: list or np.ndarray
    """
    plt.figure(figsize=(8, 6))
    lw = 2

    # per-class ROC
    for c in classes:
        plt.plot(
            roc_data[c]["fpr"], roc_data[c]["tpr"],
            lw=lw, label=f"Class {c} (AUC = {roc_data[c]['auc']:.2f})"
        )

    # micro-average ROC
    if "micro" in roc_data:
        plt.plot(
            roc_data["micro"]["fpr"], roc_data["micro"]["tpr"],
            color='deeppink', linestyle=':', linewidth=3,
            label=f"micro-average (AUC = {roc_data['micro']['auc']:.2f})"
        )

    # chance line
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Alarm Rate (FA)")
    plt.ylabel("Probability of Detection (PD)")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[ROC] Multi-class ROC curve saved to {save_path}")