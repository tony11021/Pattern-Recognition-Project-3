# dim_reduction/lda.py
import numpy as np

class LDA:
    def __init__(self, n_components=None):
        self.n_components = n_components
        self.W = None
        self.means_ = None
        self.classes_ = None
        self.eigenvalues_ = None  # 保存特徵值，可用於分析
        self.S_W = None  # 保存 within-class scatter matrix
        self.S_B = None  # 保存 between-class scatter matrix

    def fit(self, X, y):
        """
        計算 LDA 投影矩陣。
        X: (n_samples, n_features)
        y: (n_samples,)
        """
        self.classes_ = np.unique(y)
        n_features = X.shape[1]
        n_classes = len(self.classes_)

        # 計算整體平均
        mean_overall = np.mean(X, axis=0)

        # 初始化散佈矩陣
        S_W = np.zeros((n_features, n_features))
        S_B = np.zeros((n_features, n_features))

        self.means_ = {}

        for c in self.classes_:
            X_c = X[y == c]
            mean_c = np.mean(X_c, axis=0)
            self.means_[c] = mean_c

            # within-class scatter
            S_W += (X_c - mean_c).T @ (X_c - mean_c)

            # between-class scatter
            n_c = X_c.shape[0]
            mean_diff = (mean_c - mean_overall).reshape(n_features, 1)
            S_B += n_c * (mean_diff @ mean_diff.T)

        # 保存散佈矩陣供外部使用（例如計算 separability measures）
        self.S_W = S_W
        self.S_B = S_B

        # 加入正則化以提高數值穩定性
        reg = 1e-6
        S_W_reg = S_W + reg * np.eye(n_features)

        # 求解廣義特徵值問題：S_W^-1 S_B w = λ w
        eigvals, eigvecs = np.linalg.eig(np.linalg.inv(S_W_reg) @ S_B)

        # 排序並選前 n_components 個
        sorted_indices = np.argsort(eigvals)[::-1]
        self.eigenvalues_ = eigvals[sorted_indices].real
        eigvecs = eigvecs[:, sorted_indices]
        
        # 設定 n_components 的預設值
        if self.n_components is None:
            self.n_components = min(n_classes - 1, n_features)
        
        self.W = eigvecs[:, :self.n_components].real
        return self

    def transform(self, X):
        """將資料投影到 LDA 子空間"""
        return X @ self.W

    def fit_transform(self, X, y):
        self.fit(X, y)
        return self.transform(X)
    
    def get_scatter_matrices(self):
        """
        返回保存的散佈矩陣，方便外部計算 separability measures
        
        Returns:
            tuple: (S_W, S_B)
        """
        return self.S_W, self.S_B
    
    def get_projection_matrix(self):
        """
        返回投影矩陣
        
        Returns:
            numpy.ndarray: 投影矩陣 W
        """
        return self.W