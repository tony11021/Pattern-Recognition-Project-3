# classifier/kNN.py
import numpy as np
from .base import BaseClassifier

class KNNClassifier(BaseClassifier):
    """
    k-Nearest Neighbors classifier.
    Discriminant function: g_i(x) = k_i / k
    where k_i = number of neighbors belonging to class ω_i
    """
    def __init__(self, k=3):
        super().__init__()
        self.k = k
        self.train_data = None
        self.train_labels = None
        self.classes_ = None
    
    def train(self, X: np.ndarray, y: np.ndarray):
        self.train_data = X
        self.train_labels = y
        self.classes_ = np.unique(y)

    def test(self, X: np.ndarray, batch_size: int = 500):
        """
        kNN test with batch-wise distance computation to avoid memory explosion.

        Parameters:
            X: np.ndarray
                Testing samples, shape (n_test, n_features)
            batch_size: int
                Number of test samples to process per batch (default=500)
        
        Returns:
            preds: shape (n_test,)
            g_values: shape (n_test, n_classes)
        """
        n_test = X.shape[0]
        n_train = self.train_data.shape[0]
        n_classes = len(self.classes_)
        
        preds = np.empty(n_test, dtype=self.classes_.dtype)
        g_values = np.empty((n_test, n_classes), dtype=float)

        # 分批處理每個 batch 的測試資料
        for start in range(0, n_test, batch_size):
            end = min(start + batch_size, n_test)
            X_batch = X[start:end]  # shape: (batch_size, n_features)

            # 🧮 計算距離矩陣： (batch_size, n_train)
            distances = np.linalg.norm(
                X_batch[:, np.newaxis, :] - self.train_data[np.newaxis, :, :],
                axis=2
            )

            # 找出每筆測資的 k 個最近鄰居
            knn_indices = np.argpartition(distances, self.k - 1, axis=1)[:, :self.k]
            knn_labels = self.train_labels[knn_indices]  # shape: (batch_size, k)

            # 計算每個類別的投票比例（即 discriminant function 值）
            g_batch = np.zeros((end - start, n_classes), dtype=float)
            for j, c in enumerate(self.classes_):
                g_batch[:, j] = np.sum(knn_labels == c, axis=1) / self.k

            # 預測為投票比例最高的類別
            preds[start:end] = self.classes_[np.argmax(g_batch, axis=1)]
            g_values[start:end] = g_batch

            # 可選：釋放距離矩陣記憶體
            del distances, knn_indices, knn_labels, g_batch

        return preds, g_values
