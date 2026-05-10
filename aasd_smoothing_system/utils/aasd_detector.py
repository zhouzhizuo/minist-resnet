import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

class AASDDetector:
    def __init__(self, detector_type='knn'):
        """
        初始化AASD检测器
        Args:
            detector_type: 检测器类型，支持 'knn' 或 'zscore'
        """
        self.detector_type = detector_type
        if detector_type == 'knn':
            self.knn = KNeighborsClassifier(n_neighbors=5)
            self.scaler = StandardScaler()
        elif detector_type == 'zscore':
            self.mu = 0
            self.sigma = 1
        else:
            raise ValueError(f"Unsupported detector type: {detector_type}")
    
    def fit(self, benign_iterations, adv_iterations):
        """
        训练检测器
        Args:
            benign_iterations: 正常样本的攻击迭代次数
            adv_iterations: 对抗样本的攻击迭代次数
        """
        if self.detector_type == 'knn':
            X_train = np.array(benign_iterations + adv_iterations).reshape(-1, 1)
            y_train = np.array([0] * len(benign_iterations) + [1] * len(adv_iterations))
            X_train = self.scaler.fit_transform(X_train)
            self.knn.fit(X_train, y_train)
        elif self.detector_type == 'zscore':
            benign_iterations = np.array(benign_iterations)
            self.mu = np.mean(benign_iterations)
            self.sigma = np.std(benign_iterations) if np.std(benign_iterations) > 0 else 1.0
            print(f"Benign iterations - Mean: {self.mu:.2f}, Std: {self.sigma:.2f}, Min: {benign_iterations.min()}, Max: {benign_iterations.max()}")
            adv_iterations = np.array(adv_iterations)
            print(f"Adv iterations - Mean: {np.mean(adv_iterations):.2f}, Std: {np.std(adv_iterations):.2f}, Min: {adv_iterations.min()}, Max: {adv_iterations.max()}")
    
    def predict(self, iterations, threshold=0.3):
        """
        预测样本是否异常
        Args:
            iterations: 攻击迭代次数列表
            threshold: Z-score阈值，默认0.3（基于实际数据分布调整）
        Returns:
            is_abnormal: 异常样本标记列表，1表示异常，0表示正常
        """
        if self.detector_type == 'knn':
            X_test = np.array(iterations).reshape(-1, 1)
            X_test = self.scaler.transform(X_test)
            return self.knn.predict(X_test)
        elif self.detector_type == 'zscore':
            iterations = np.array(iterations)
            z_scores = (iterations - self.mu) / self.sigma
            predictions = (z_scores < -threshold).astype(int)
            return predictions
