# classifier/parzen_window.py
import numpy as np
from .base import BaseClassifier

class ParzenWindowClassifier(BaseClassifier):
    """
    Parzen Window classifier with Gaussian kernel.
    Discriminant function: g_i(x) = P(ω_i) * p(x|ω_i)
    where p(x|ω_i) = (1/n_i) * Σ K((x - x_j)/h)
    """
    def __init__(self, h=1.0):
        super().__init__()
        self.h = h
        self.train_data = None
        self.train_labels = None
        self.classes_ = None
        self.class_data_ = None  # 預先分組以提升效能
    
    def train(self, X: np.ndarray, y: np.ndarray):
        self.train_data = X
        self.train_labels = y
        self.classes_ = np.unique(y)
        
        # 預先分組每個類別的資料
        self.class_data_ = {}
        for c in self.classes_:
            self.class_data_[c] = X[y == c]
    
    def _gaussian_kernel(self, X_test, X_train):
        """
        向量化計算 Gaussian kernel
        X_test: (n_test, n_features)
        X_train: (n_train, n_features)
        Returns: (n_test, n_train)
        """
        # 計算 ||x - x_j||^2 / h^2
        diff = X_test[:, np.newaxis, :] - X_train[np.newaxis, :, :]
        squared_dist = np.sum((diff / self.h) ** 2, axis=2)
        
        # K(u) = (1/(2π)^(d/2)) * exp(-0.5 * ||u||^2)
        # 注意: 常數項在比較時可以省略,但這裡保留以得到正確的機率密度估計
        d = X_train.shape[1]
        coeff = 1 / ((2 * np.pi) ** (d / 2) * (self.h ** d))
        kernel_values = coeff * np.exp(-0.5 * squared_dist)
        
        return kernel_values
    
    def _gaussian_kernel_batch(self, X_test, X_train, batch_size=500):
        """
        Memory-safe Gaussian kernel computation.
        Returns kernel matrix (n_test, n_train) in a memory-efficient way.
        """
        n_test = X_test.shape[0]
        n_train = X_train.shape[0]
        d = X_train.shape[1]
        coeff = 1 / ((2 * np.pi) ** (d / 2) * (self.h ** d))
        
        kernel_matrix = np.empty((n_test, n_train), dtype=float)
        
        for start in range(0, n_test, batch_size):
            end = min(start + batch_size, n_test)
            diff = X_test[start:end, np.newaxis, :] - X_train[np.newaxis, :, :]
            squared_dist = np.sum((diff / self.h) ** 2, axis=2)
            kernel_matrix[start:end] = coeff * np.exp(-0.5 * squared_dist)
            del diff, squared_dist  # 釋放暫存
        return kernel_matrix

    def test(self, X: np.ndarray):
        """
        Returns:
            preds: shape (n_samples,)
            g_values: shape (n_samples, n_classes)
        """
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        g_values = np.zeros((n_samples, n_classes), dtype=float)
        
        for j, c in enumerate(self.classes_):
            Xc = self.class_data_[c]
            prior = Xc.shape[0] / self.train_data.shape[0]
            
            # 向量化計算所有測試樣本對這個類別的 kernel 值
            kernel_values = self._gaussian_kernel_batch(X, Xc)  # (n_samples, n_c)
            likelihood = np.mean(kernel_values, axis=1)  # (n_samples,)
            
            g_values[:, j] = prior * likelihood
        
        preds = self.classes_[np.argmax(g_values, axis=1)]
        return preds, g_values