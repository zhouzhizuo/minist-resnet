
import torch
import torch.nn as nn
import numpy as np
import os
import pickle
from scipy.stats import norm
from statsmodels.stats.proportion import proportion_confint
from torchvision.models import resnet18

def get_resnet18_mnist():
    """获取适用于MNIST的ResNet-18模型"""
    model = resnet18(pretrained=False)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 10)
    return model

class Smooth:
    ABSTAIN = -1
    
    def __init__(self, base_classifier, num_classes, sigma):
        self.base_classifier = base_classifier
        self.num_classes = num_classes
        self.sigma = sigma
    
    def certify(self, x: torch.tensor, n0: int, n: int, alpha: float, batch_size: int) -> tuple:
        self.base_classifier.eval()
        counts_selection = self._sample_noise(x, n0, batch_size)
        cAHat = counts_selection.argmax().item()
        counts_estimation = self._sample_noise(x, n, batch_size)
        nA = counts_estimation[cAHat].item()
        pABar = self._lower_confidence_bound(nA, n, alpha)
        if pABar < 0.5:
            return Smooth.ABSTAIN, 0.0
        else:
            radius = self.sigma * norm.ppf(pABar)
            return cAHat, radius
    
    def _sample_noise(self, x: torch.tensor, num: int, batch_size) -> np.ndarray:
        from math import ceil
        with torch.no_grad():
            counts = np.zeros(self.num_classes, dtype=int)
            for _ in range(ceil(num / batch_size)):
                this_batch_size = min(batch_size, num)
                num -= this_batch_size
                batch = x.repeat((this_batch_size, 1, 1, 1))
                noise = torch.randn_like(batch, device='cuda') * self.sigma
                predictions = self.base_classifier(batch + noise).argmax(1)
                counts += self._count_arr(predictions.cpu().numpy(), self.num_classes)
            return counts
    
    def _count_arr(self, arr: np.ndarray, length: int) -> np.ndarray:
        counts = np.zeros(length, dtype=int)
        for idx in arr:
            counts[idx] += 1
        return counts
    
    def _lower_confidence_bound(self, NA: int, N: int, alpha: float) -> float:
        """ Returns a (1 - alpha) lower confidence bound on a bernoulli proportion.
        This function uses the Clopper-Pearson method.
        :param NA: the number of "successes"
        :param N: the number of total draws
        :param alpha: the confidence level
        :return: a lower bound on the binomial proportion which holds true w.p at least (1 - alpha) over the samples
        """
        return proportion_confint(NA, N, alpha=2 * alpha, method="beta")[0]

def predict_knn(knn, X):
    if isinstance(X, torch.Tensor):
        X = X.cpu().numpy()
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return knn.predict(X)

def load_detectors(linf_dir, l2_dir, suffix=''):
    with open(os.path.join(linf_dir, f'knn_detector_linf{suffix}.pkl'), 'rb') as f:
        knn_linf = pickle.load(f)
    with open(os.path.join(l2_dir, f'knn_detector_l2{suffix}.pkl'), 'rb') as f:
        knn_l2 = pickle.load(f)
    return knn_linf, knn_l2

def main():
    model = get_resnet18_mnist().to('cuda')
    model_path = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\models\resnet18_model.pth'
    model.load_state_dict(torch.load(model_path, map_location='cuda'))
    model.eval()
    
    smooth_classifier = Smooth(model, num_classes=10, sigma=0.25)
    
    base_dir = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\cost_test_all'
    sample_types = ['autoattack', 'bim', 'clean', 'deepfool', 'fgsm', 'pgd']
    
    # 平滑梯度模式
    print("处理平滑梯度模式...")
    smooth_grad_dir = os.path.join(base_dir, 'smooth_grad')
    knn_linf, knn_l2 = load_detectors(
        r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\detectors_linf_smoothed',
        r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\detectors_l2_smoothed',
        '_smoothed'
    )
    
    results_dir = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\results'
    os.makedirs(results_dir, exist_ok=True)
    
    for sample_type in sample_types:
        cost_file = os.path.join(smooth_grad_dir, f'{sample_type}_costs.pth')
        data = torch.load(cost_file)
        
        images = data['images']
        l2_costs = np.array(data['l2_costs'])
        
        knn_l2_pred = predict_knn(knn_l2, l2_costs)
        
        results = []
        for i in range(len(images)):
            img = images[i].unsqueeze(0).to('cuda')
            _, radius = smooth_classifier.certify(img, n0=100, n=1000, alpha=0.001, batch_size=50)
            
            attack_cost = l2_costs[i]
            is_anomaly = int(knn_l2_pred[i])
            
            results.append(f"{attack_cost} {radius:.6f} {is_anomaly}")
        
        output_file = os.path.join(results_dir, f'smooth_grad_{sample_type}_certify.txt')
        with open(output_file, 'w') as f:
            f.write('\n'.join(results))
        print(f"已保存 {output_file}")
    
    # 标准梯度模式
    print("\n处理标准梯度模式...")
    standard_grad_dir = os.path.join(base_dir, 'standard_grad')
    knn_linf, knn_l2 = load_detectors(
        r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\detectors_linf_smoothed_not',
        r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\detectors_l2_smoothed_not',
        '_smoothed_not'
    )
    
    for sample_type in sample_types:
        cost_file = os.path.join(standard_grad_dir, f'{sample_type}_costs.pth')
        data = torch.load(cost_file)
        
        images = data['images']
        l2_costs = np.array(data['l2_costs'])
        
        knn_l2_pred = predict_knn(knn_l2, l2_costs)
        
        results = []
        for i in range(len(images)):
            img = images[i].unsqueeze(0).to('cuda')
            _, radius = smooth_classifier.certify(img, n0=100, n=1000, alpha=0.001, batch_size=50)
            
            attack_cost = l2_costs[i]
            is_anomaly = int(knn_l2_pred[i])
            
            results.append(f"{attack_cost} {radius:.6f} {is_anomaly}")
        
        output_file = os.path.join(results_dir, f'standard_grad_{sample_type}_certify.txt')
        with open(output_file, 'w') as f:
            f.write('\n'.join(results))
        print(f"已保存 {output_file}")

if __name__ == "__main__":
    main()
