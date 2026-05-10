import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST, CIFAR10
import foolbox as fb
import numpy as np
from tqdm import tqdm
import os
import torchattacks
from scipy.stats import norm
from statsmodels.stats.proportion import proportion_confint
from math import ceil


class Smooth(object):
    """A smoothed classifier g """

    # to abstain, Smooth returns this int
    ABSTAIN = -1

    def __init__(self, base_classifier: torch.nn.Module, num_classes: int, sigma: float):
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

    def _lower_confidence_bound(self, NA: int, N: int, alpha: float) -> float:
        return proportion_confint(NA, N, alpha=2 * alpha, method="beta")[0]

def generate_adversarial_samples_torchattacks(model, smooth_classifier, dataset, attack_name, eps=0.1, device='cuda', save_path=None):
    """
    使用torchattacks库生成训练用对抗样本（让平滑分类器失败）
    Args:
        model: 基础模型
        smooth_classifier: 平滑分类器
        dataset: 数据集
        attack_name: 攻击方法名称，支持 'fgsm', 'bim', 'cw', 'jsma'
        eps: 扰动大小
        device: 设备
        save_path: 保存路径
    Returns:
        adv_images: 对抗样本
        labels: 真实标签
        success_mask: 成功攻击的标记
    """
    model.eval()

    # 创建DataLoader
    loader = DataLoader(dataset, batch_size=100, shuffle=False)

    # 根据攻击名称选择torchattacks攻击方法
    if attack_name == 'fgsm':
        attack = torchattacks.FGSM(model, eps=0.3)
    elif attack_name == 'bim':
        attack = torchattacks.BIM(model, eps=0.3, alpha=0.03, steps=10)
    elif attack_name == 'cw':
        attack = torchattacks.CW(model, c=1, kappa=0, steps=50, lr=0.01)
    elif attack_name == 'jsma':
        attack = torchattacks.JSMA(model, theta=1.0, gamma=0.1)
    else:
        raise ValueError(f"Unsupported attack: {attack_name}")

    adv_images = []
    labels = []
    success_mask = []

    print(f"Generating {attack_name.upper()} adversarial samples (eps={eps}) for smoothed classifier...")

    max_samples = 250
    collected_samples = 0
    
    # 创建进度条，显示已收集的成功样本数
    pbar = tqdm(total=max_samples, desc=f'{attack_name.upper()} - Collected samples')

    for images, targets in loader:
        if collected_samples >= max_samples:
            break
            
        images = images.to(device)
        targets = targets.to(device)

        # 检查平滑分类器的原始预测是否正确
        # 先筛选出平滑分类器能正确预测的样本
        smooth_correct_mask = []
        for img, tgt in zip(images, targets):
            pred = smooth_classifier.predict(img, n=100, alpha=0.01, batch_size=100)
            smooth_correct = (pred == tgt.item())
            smooth_correct_mask.append(smooth_correct)
        
        smooth_correct_mask = torch.tensor(smooth_correct_mask, device=device)
        
        # 只处理平滑分类器原始预测正确的样本
        correct_images = images[smooth_correct_mask]
        correct_targets = targets[smooth_correct_mask]

        if len(correct_images) == 0:
            continue

        # 生成对抗样本
        adv = attack(correct_images, correct_targets)

        # 使用平滑分类器检查攻击是否成功
        attack_success_list = []
        for img, tgt in zip(adv, correct_targets):
            pred = smooth_classifier.predict(img, n=100, alpha=0.01, batch_size=100)
            success = (pred != tgt.item())
            attack_success_list.append(success)
        
        attack_success = torch.tensor(attack_success_list, device=device)

        # 只保存攻击成功的样本（让平滑分类器失败的样本）
        success_images = adv[attack_success]
        success_labels = correct_targets[attack_success]
        success_masks = attack_success[attack_success]

        # 计算还需要多少样本
        remaining = max_samples - collected_samples
        if len(success_images) > remaining:
            success_images = success_images[:remaining]
            success_labels = success_labels[:remaining]
            success_masks = success_masks[:remaining]

        # 添加到列表
        adv_images.append(success_images.cpu())
        labels.append(success_labels.cpu())
        success_mask.append(success_masks.cpu())

        # 更新计数
        collected_samples += len(success_images)
        pbar.update(len(success_images))

        # 检查是否达到目标数量
        if collected_samples >= max_samples:
            break

    pbar.close()
    if collected_samples < max_samples:
        print(f"Warning: Only collected {collected_samples}/{max_samples} samples for {attack_name.upper()}")

    # 合并所有样本
    if adv_images:
        adv_images = torch.cat(adv_images)
        labels = torch.cat(labels)
        success_mask = torch.cat(success_mask)
    else:
        # 如果没有成功样本，返回空张量
        adv_images = torch.tensor([])
        labels = torch.tensor([])
        success_mask = torch.tensor([])

    print(f"Selected {len(adv_images)} samples that fool the smoothed classifier (target: {max_samples})")

    # 保存对抗样本
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({
            'adv_images': adv_images,
            'labels': labels,
            'success_mask': success_mask,
            'attack_name': attack_name,
            'eps': eps
        }, save_path)
        print(f"Adversarial samples saved to {save_path}")

    return adv_images, labels, success_mask

def generate_clean_samples(model, smooth_classifier, dataset, num_samples=1000, device='cuda', save_path=None):
    """
    生成干净的样本（确保平滑分类器分类正确）
    Args:
        model: 基础模型
        smooth_classifier: 平滑分类器
        dataset: 数据集
        num_samples: 需要的样本数量
        device: 设备
        save_path: 保存路径
    Returns:
        clean_images: 干净样本
        labels: 真实标签
    """
    model.eval()

    # 创建DataLoader
    loader = DataLoader(dataset, batch_size=100, shuffle=False)

    clean_images = []
    labels = []

    print(f"Generating {num_samples} clean samples (correctly classified by smoothed classifier)...")

    for images, targets in tqdm(loader, desc='Clean samples'):
        images = images.to(device)
        targets = targets.to(device)

        # 使用平滑分类器检查是否分类正确
        smooth_correct_mask = []
        for img, tgt in zip(images, targets):
            pred = smooth_classifier.predict(img, n=100, alpha=0.01, batch_size=100)
            smooth_correct = (pred == tgt.item())
            smooth_correct_mask.append(smooth_correct)
        
        smooth_correct_mask = torch.tensor(smooth_correct_mask, device=device)

        # 只保存分类正确的样本
        correct_images = images[smooth_correct_mask]
        correct_labels = targets[smooth_correct_mask]

        clean_images.append(correct_images.cpu())
        labels.append(correct_labels.cpu())

        # 如果已经收集足够的样本，停止
        total_collected = sum(len(img) for img in clean_images)
        if total_collected >= num_samples:
            break

    clean_images = torch.cat(clean_images)
    labels = torch.cat(labels)

    # 只保留需要的数量
    clean_images = clean_images[:num_samples]
    labels = labels[:num_samples]

    print(f"Selected {len(clean_images)} correctly classified samples by smoothed classifier")

    # 保存干净样本
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({
            'clean_images': clean_images,
            'labels': labels
        }, save_path)
        print(f"Clean samples saved to {save_path}")

    return clean_images, labels

def load_adversarial_samples(path):
    """
    加载对抗样本
    Args:
        path: 对抗样本路径
    Returns:
        adv_images: 对抗样本
        labels: 真实标签
        success_mask: 成功攻击的标记
    """
    data = torch.load(path)
    return data['adv_images'], data['labels'], data['success_mask']

def load_clean_samples(path):
    """
    加载干净样本
    Args:
        path: 干净样本路径
    Returns:
        clean_images: 干净样本
        labels: 真实标签
    """
    data = torch.load(path)
    return data['clean_images'], data['labels']

def generate_detector_training_samples(model, smooth_classifier, dataset, attacks=['fgsm', 'bim', 'cw', 'jsma'], eps=0.1, num_clean=1000, device='cuda', save_dir='detector_samples'):
    """
    生成用于训练检测器的样本（对抗样本+干净样本）
    Args:
        model: 基础模型
        smooth_classifier: 平滑分类器
        dataset: 数据集
        attacks: 攻击方法列表
        eps: 扰动大小
        num_clean: 干净样本数量
        device: 设备
        save_dir: 保存目录
    """
    # 生成对抗样本
    for attack_name in attacks:
        save_path = f"{save_dir}/{attack_name}_eps{eps}.pth"

        # 检查是否已存在
        if os.path.exists(save_path):
            print(f"Found existing {attack_name} adversarial samples at {save_path}, skipping...")
            continue

        # 生成对抗样本（只保存攻击成功的）
        adv_images, labels, success_mask = generate_adversarial_samples_torchattacks(
            model, smooth_classifier, dataset, attack_name, eps=eps, device=device, save_path=save_path
        )

        # 统计信息
        print(f"{attack_name.upper()} - Generated {len(adv_images)} successful samples")

    # 生成干净样本
    clean_save_path = f"{save_dir}/clean_samples.pth"
    if not os.path.exists(clean_save_path):
        clean_images, labels = generate_clean_samples(
            model, smooth_classifier, dataset, num_samples=num_clean, device=device, save_path=clean_save_path
        )
    else:
        print(f"Found existing clean samples at {clean_save_path}, skipping...")

def get_resnet18_mnist():
    """
    获取适用于MNIST的ResNet-18模型
    """
    from torchvision.models import resnet18
    
    model = resnet18(pretrained=False)
    # 修改第一层卷积，从3通道改为1通道
    model.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
    # 修改最后一层全连接，确保输出10类
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 10)
    return model


if __name__ == '__main__':
    # 加载MNIST数据集
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = MNIST(root='./data', train=True, download=True, transform=transform)

    # 创建ResNet-18模型（适用于MNIST）
    model = get_resnet18_mnist().to('cuda')

    # 加载预训练模型
    model_path = 'models/resnet18_model.pth'
    if os.path.exists(model_path):
        print(f"Loading model from {model_path}...")
        model.load_state_dict(torch.load(model_path, map_location='cuda'))
    else:
        print(f"Model not found at {model_path}, please train model first!")
        exit()

    # 创建平滑分类器
    sigma = 0.25
    num_classes = 10
    smooth_classifier = Smooth(model, num_classes, sigma)
    print(f"Created smoothed classifier with sigma = {sigma}")

    # 生成用于训练检测器的样本
    print("="*60)
    print("Generating samples for detector training (targeting smoothed classifier)...")
    print("="*60)
    print("\nAttacks: FGSM, BIM, CW, JSMA (only samples that fool the smoothed classifier, 250 each)")
    print("Clean samples: 1000 (correctly classified by model)")
    print("="*60)

    detector_attacks = ['fgsm', 'bim', 'cw', 'jsma']
    eps = 0.1
    save_dir = 'detector_samples_smoothed'
    generate_detector_training_samples(model, smooth_classifier, train_dataset, attacks=detector_attacks, eps=eps, num_clean=1000, device='cuda', save_dir=save_dir)

    print("\nAll detector training samples generated successfully!")
    print(f"Location: {save_dir}/")
    print(f"  - fgsm_eps0.1.pth (250 samples that fool smoothed classifier)")
    print(f"  - bim_eps0.1.pth (250 samples that fool smoothed classifier)")
    print(f"  - cw_eps0.1.pth (250 samples that fool smoothed classifier)")
    print(f"  - jsma_eps0.1.pth (250 samples that fool smoothed classifier)")
    print(f"  - clean_samples.pth (1000 correctly classified samples)")
