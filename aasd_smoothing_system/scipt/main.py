import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from attacks.attack_methods import AttackMethods
from utils.aasd_detector import AASDDetector
from smoothing.randomized_smoothing import Smooth
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST, CIFAR10
import numpy as np
from tqdm import tqdm

class TwoLayerDefenseSystem:
    def __init__(self, base_model, num_classes, sigma=0.25, device='cuda'):
        """
        初始化两层防御系统
        Args:
            base_model: 基础分类模型
            num_classes: 类别数
            sigma: 随机平滑的噪声水平
            device: 设备，默认为'cuda'
        """
        self.base_model = base_model.to(device)
        self.num_classes = num_classes
        self.sigma = sigma
        self.device = device
        
        # 初始化AASD检测模块
        self.attack_methods = AttackMethods(base_model, device)
        self.aasd_detector = AASDDetector(detector_type='zscore')
        
        # 初始化随机平滑防御模块
        self.smoother = Smooth(base_model, num_classes, sigma, device)
    
    def train_detector(self, benign_loader, adv_loader, attack_method='bim'):
        """
        训练AASD检测器
        Args:
            benign_loader: 正常样本的DataLoader
            adv_loader:  adversarial样本的DataLoader
            attack_method: 攻击方法
        """
        # 收集正常样本的攻击迭代次数
        benign_iterations = []
        for images, labels in tqdm(benign_loader, desc='Processing benign samples'):
            images = images.to(self.device)
            labels = labels.to(self.device)
            iterations = self.attack_methods.calculate_attack_iterations(images, labels, attack_method)
            benign_iterations.extend(iterations)
        
        # 收集adversarial样本的攻击迭代次数
        adv_iterations = []
        for images, labels in tqdm(adv_loader, desc='Processing adversarial samples'):
            images = images.to(self.device)
            labels = labels.to(self.device)
            iterations = self.attack_methods.calculate_attack_iterations(images, labels, attack_method)
            adv_iterations.extend(iterations)
        
        # 训练检测器
        self.aasd_detector.fit(benign_iterations, adv_iterations)
        print(f"Detector trained with {len(benign_iterations)} benign samples and {len(adv_iterations)} adversarial samples")
    
    def defend_batch(self, x, attack_method='bim', threshold=0.3, n0=100, n=10000, alpha=0.001, batch_size=100):
        """
        批量执行两层防御
        Args:
            x: 输入图像 [batch_size, channels, height, width]
            attack_method: 攻击方法
            threshold: Z-score阈值，默认0.3
            n0: 随机平滑选择阶段的样本数
            n: 随机平滑估计阶段的样本数
            alpha: 失败概率
            batch_size: 批处理大小
        Returns:
            results: 防御结果，包含检测结果和认证半径
        """
        batch_size = x.shape[0]
        final_results = [None] * batch_size
        
        # 批量计算攻击迭代次数
        pred = self.base_model(x).argmax(dim=1)
        iterations = self.attack_methods.calculate_attack_iterations(x, pred, attack_method)
        
        # 批量判断是否为异常样本
        is_abnormal_list = self.aasd_detector.predict(iterations, threshold)
        
        # 对正常样本执行随机平滑
        normal_indices = [i for i, is_abnormal in enumerate(is_abnormal_list) if not is_abnormal]
        abnormal_indices = [i for i, is_abnormal in enumerate(is_abnormal_list) if is_abnormal]
        
        # 处理异常样本
        for i in abnormal_indices:
            final_results[i] = {'is_abnormal': True, 'prediction': -1, 'radius': 0.0}
        
        # 处理正常样本
        if normal_indices:
            normal_x = x[normal_indices]
            for i, idx in enumerate(normal_indices):
                x_i = normal_x[i:i+1]
                prediction, radius = self.smoother.certify(x_i, n0, n, alpha, batch_size)
                final_results[idx] = {'is_abnormal': False, 'prediction': prediction, 'radius': radius}
        
        return final_results

# 示例：使用MNIST数据集
if __name__ == '__main__':
    # 加载预训练模型
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(28*28, 128),
        nn.ReLU(),
        nn.Linear(128, 10)
    )
    
    # 加载MNIST数据集
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = MNIST(root='./data', train=False, download=True, transform=transform)
    
    # 创建DataLoader
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # 初始化两层防御系统
    system = TwoLayerDefenseSystem(model, num_classes=10, sigma=0.25)
    
    # 训练检测器（这里使用训练集的子集作为正常样本，使用FGSM生成adversarial样本）
    # 注意：实际应用中应该使用专门生成的adversarial样本
    print("Training detector...")
    # 为了演示，我们只使用少量样本
    small_train_loader = DataLoader(train_dataset, batch_size=100, shuffle=True)
    small_test_loader = DataLoader(test_dataset, batch_size=100, shuffle=True)
    system.train_detector(small_train_loader, small_test_loader)
    
    # 测试防御系统
    print("Testing defense system...")
    correct = 0
    total = 0
    for images, labels in tqdm(test_loader, desc='Testing'):
        images = images.to('cuda')
        labels = labels.to('cuda')
        
        # 执行防御
        results = system.defend_batch(images)
        
        # 统计结果
        for i, result in enumerate(results):
            if not result['is_abnormal'] and result['prediction'] == labels[i].item():
                correct += 1
            total += 1
    
    print(f"Accuracy: {correct / total:.4f}")
