# stratified K-fold cross-validation
import numpy as np
from evaluation import utils

def stratified_k_fold(X, y, k, seed):
    """
    Perform stratified K-fold cross-validation split.
    
    Parameters:
        X (np.ndarray): Feature data, shape (n_samples, n_features)
        y (np.ndarray): Labels, shape (n_samples,)
        k (int): Number of folds
        seed (int): Random seed for reproducibility
    
    Returns:
        list of tuples: Each tuple contains (X_train, y_train, X_test, y_test) for each fold
    """
    np.random.seed(seed)
    unique_classes, class_counts = np.unique(y, return_counts=True)
    folds = [[] for _ in range(k)]
    
    # Create stratified folds
    for cls, count in zip(unique_classes, class_counts):
        cls_indices = np.where(y == cls)[0]
        np.random.shuffle(cls_indices)
        fold_sizes = [count // k + (1 if i < count % k else 0) for i in range(k)]
        
        current = 0
        for fold_index in range(k):
            start, end = current, current + fold_sizes[fold_index]
            folds[fold_index].extend(cls_indices[start:end])
            current = end
    
    # Generate train-test splits for each fold
    splits = []
    for i in range(k):
        test_indices = folds[i]
        train_indices = [idx for fold in folds if fold is not folds[i] for idx in fold]
        
        X_train, y_train = X[train_indices], y[train_indices]
        X_test, y_test = X[test_indices], y[test_indices]
        
        splits.append((X_train, y_train, X_test, y_test))
    
    return splits