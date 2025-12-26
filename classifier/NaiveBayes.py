# classifier/NaiveBayes.py
import numpy as np
from .base import BaseClassifier

class GaussianNB(BaseClassifier):
    """
    Gaussian Naive Bayes classifier.
    Discriminant function: g_i(x) = log P(x|ω_i) + log P(ω_i)
    """

    def __init__(self, eps=1e-9):
        self.eps = eps
        self.classes_ = None
        self.class_priors_ = None
        self.mean_ = None
        self.var_ = None

    def train(self, X: np.ndarray, y: np.ndarray):
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]

        self.mean_ = np.zeros((n_classes, n_features))
        self.var_ = np.zeros((n_classes, n_features))
        self.class_priors_ = np.zeros(n_classes)

        for i, c in enumerate(self.classes_):
            Xc = X[y == c]
            self.mean_[i, :] = np.mean(Xc, axis=0)
            self.var_[i, :] = np.var(Xc, axis=0) + self.eps
            self.class_priors_[i] = Xc.shape[0] / X.shape[0]

    def _log_likelihood(self, X: np.ndarray) -> np.ndarray:
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        ll = np.zeros((n_samples, n_classes))
        
        for i in range(n_classes):
            mean = self.mean_[i]
            var = self.var_[i]
            # 修正: constant term 應該對所有樣本相同
            const = -0.5 * np.sum(np.log(2 * np.pi * var))
            # log P(x|ω_i) = const - 0.5 * Σ((x - μ)² / σ²)
            log_likelihood = const - 0.5 * np.sum(((X - mean) ** 2) / var, axis=1)
            # g_i(x) = log P(x|ω_i) + log P(ω_i)
            ll[:, i] = log_likelihood + np.log(self.class_priors_[i])
        
        return ll

    def test(self, X: np.ndarray):
        """
        Returns:
            preds: shape (n_samples,)
            g_values: shape (n_samples, n_classes)
        """
        g_values = self._log_likelihood(X)
        preds = self.classes_[np.argmax(g_values, axis=1)]
        return preds, g_values