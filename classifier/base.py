from abc import ABC
import numpy as np

class BaseClassifier(ABC):
    def __init__(self):
        pass

    def train(self, X: np.ndarray, y: np.ndarray):
        raise NotImplementedError("Train method not implemented.")
    
    def test(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns:
            preds: shape (n_samples,)
            g_values: shape (n_samples, n_classes)
        """
        raise NotImplementedError("Test method not implemented.")