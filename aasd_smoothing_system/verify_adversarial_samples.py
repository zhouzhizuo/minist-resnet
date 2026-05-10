import torch
import torch.nn as nn
import torchvision.transforms as transforms
import os
from scipy.stats import norm
from statsmodels.stats.proportion import proportion_confint
from math import ceil
import numpy as np

class Smooth(object):
    """A smoothed classifier g """

    def __init__(self, base_classifier: torch.nn.Module, num_classes: int, sigma: float):
        self.base_classifier = base_classifier
        self.num_classes = num_classes
        self.sigma = sigma

    def predict(self, x: torch.tensor, n: int, alpha: float, batch_size: int) -> int:
        self.base_classifier.eval()
        counts = self._sample_noise(x, n, batch_size)
        return counts.argmax().item()

    def _sample_noise(self, x: torch.tensor, num: int, batch_size) -> np.ndarray:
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

class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(16*4*4, 120)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(120, 84)
        self.relu4 = nn.ReLU()
        self.fc3 = nn.Linear(84, 10)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu3(x)
        x = self.fc2(x)
        x = self.relu4(x)
        x = self.fc3(x)
        return x

def verify_adversarial_samples():
    # 加载模型
    model = LeNet().to('cuda')
    model_path = 'models/lenet_model.pth'
    model.load_state_dict(torch.load(model_path, map_location='cuda'))
    model.eval()
    print(f"Loaded model from {model_path}")

    # 创建平滑分类器
    sigma = 0.25
    smooth_classifier = Smooth(model, 10, sigma)
    print(f"Created smoothed classifier with sigma = {sigma}")

    # 对抗样本目录
    samples_dir = 'detector_samples_smoothed'
    sample_files = [f for f in os.listdir(samples_dir) if f.endswith('.pth') and 'clean' not in f.lower()]
    
    print(f"\n{'='*60}")
    print("Verifying adversarial samples against smoothed classifier")
    print(f"{'='*60}")

    total_samples = 0
    total_fooled = 0

    for sample_file in sample_files:
        file_path = os.path.join(samples_dir, sample_file)
        data = torch.load(file_path)
        
        if 'adv_images' in data:
            images = data['adv_images'].to('cuda')
            labels = data['labels'].to('cuda')
        elif 'clean_images' in data:
            images = data['clean_images'].to('cuda')
            labels = data['labels'].to('cuda')
        else:
            print(f"Unknown format: {sample_file}")
            continue

        print(f"\nProcessing: {sample_file}")
        print(f"Total samples: {len(images)}")

        fooled_count = 0
        for i in range(len(images)):
            img = images[i]
            label = labels[i].item()
            
            # 使用平滑分类器预测
            pred = smooth_classifier.predict(img, n=100, alpha=0.01, batch_size=100)
            
            if pred != label:
                fooled_count += 1

        fooled_rate = fooled_count / len(images) * 100
        print(f"Fooled smoothed classifier: {fooled_count}/{len(images)} ({fooled_rate:.1f}%)")
        
        total_samples += len(images)
        total_fooled += fooled_count

    print(f"\n{'='*60}")
    print(f"Total: {total_fooled}/{total_samples} ({total_fooled/total_samples*100:.1f}%) samples fool the smoothed classifier")
    print(f"{'='*60}")

    # 验证干净样本
    clean_path = os.path.join(samples_dir, 'clean_samples.pth')
    if os.path.exists(clean_path):
        print(f"\n{'='*60}")
        print("Verifying clean samples against smoothed classifier")
        print(f"{'='*60}")
        
        data = torch.load(clean_path)
        images = data['clean_images'].to('cuda')
        labels = data['labels'].to('cuda')
        
        correct_count = 0
        for i in range(len(images)):
            img = images[i]
            label = labels[i].item()
            
            pred = smooth_classifier.predict(img, n=100, alpha=0.01, batch_size=100)
            
            if pred == label:
                correct_count += 1
        
        correct_rate = correct_count / len(images) * 100
        print(f"Clean samples correctly classified: {correct_count}/{len(images)} ({correct_rate:.1f}%)")

if __name__ == '__main__':
    verify_adversarial_samples()
