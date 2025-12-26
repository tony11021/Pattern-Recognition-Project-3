import numpy as np

def stratified_split(X,y,test_size,seed):
    """
    Stratified split of dataset into training and testing sets.
    
    Parameters:
        X (np.ndarray): Feature data, shape (n_samples, n_features)
        y (np.ndarray): Labels, shape (n_samples,)
        test_size (float): Proportion of the dataset to include in the test split (between 0 and 1)
        seed (int): Random seed for reproducibility
    """
    np.random.seed(seed)
    unique_classes, class_counts = np.unique(y, return_counts=True)
    train_indices = []
    test_indices = []

    for cls, count in zip(unique_classes, class_counts):
        cls_indices = np.where(y == cls)[0]
        np.random.shuffle(cls_indices)
        split_point = int(count * (1 - test_size))
        train_indices.extend(cls_indices[:split_point])
        test_indices.extend(cls_indices[split_point:])

    return (X[train_indices], y[train_indices]), (X[test_indices], y[test_indices])

def standardize(X_train, X_test):
    """
    Standardize features by removing the mean and scaling to unit variance.
    
    Parameters:
        X_train (np.ndarray): Training feature data, shape (n_samples_train, n_features)
        X_test (np.ndarray): Testing feature data, shape (n_samples_test, n_features)
    """
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0) + 1e-9  # avoid division by zero
    X_train_std = (X_train - mean) / std
    X_test_std = (X_test - mean) / std
    return X_train_std, X_test_std

def random_oversample(X, y):
    """
    Perform random oversampling to balance class distribution.
    
    Parameters:
        X (np.ndarray): Feature data, shape (n_samples, n_features)
        y (np.ndarray): Labels, shape (n_samples,)
    
    Returns:
        X_resampled (np.ndarray): Resampled feature data
        y_resampled (np.ndarray): Resampled labels
    """
    unique_classes, class_counts = np.unique(y, return_counts=True)
    max_count = np.max(class_counts)
    
    resampled_indices = []
    for cls in unique_classes:
        cls_indices = np.where(y == cls)[0]
        num_to_add = max_count - len(cls_indices)
        if num_to_add > 0:
            additional_indices = np.random.choice(cls_indices, size=num_to_add, replace=True)
            resampled_indices.extend(additional_indices)
        resampled_indices.extend(cls_indices)
    
    np.random.shuffle(resampled_indices)
    return X[resampled_indices], y[resampled_indices]

def random_undersample(X, y):
    """
    Perform random undersampling to balance class distribution.
    
    Parameters:
        X (np.ndarray): Feature data, shape (n_samples, n_features)
        y (np.ndarray): Labels, shape (n_samples,)
    
    Returns:
        X_resampled (np.ndarray): Resampled feature data
        y_resampled (np.ndarray): Resampled labels
    """
    unique_classes, class_counts = np.unique(y, return_counts=True)
    min_count = np.min(class_counts)
    
    resampled_indices = []
    for cls in unique_classes:
        cls_indices = np.where(y == cls)[0]
        np.random.shuffle(cls_indices)
        resampled_indices.extend(cls_indices[:min_count])
    
    np.random.shuffle(resampled_indices)
    return X[resampled_indices], y[resampled_indices]