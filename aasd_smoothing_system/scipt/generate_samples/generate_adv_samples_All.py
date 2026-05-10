import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST, CIFAR10
from torchvision.models import resnet18
import foolbox as fb
import numpy as np
from tqdm import tqdm
import os
import torchattacks

def get_resnet18_mnist():
    """
    获取适用于MNIST的ResNet-18模型
    """
    model = resnet18(pretrained=False)
    # 修改第一层卷积，从3通道改为1通道
    model.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
    # 修改最后一层全连接，确保输出10类
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 10)
    return model

#生成测试用对抗样本
def generate_adversarial_samples_foolbox(model, dataset, attack_name, eps=0.3, device='cuda', save_path=None, num_samples=1000):
    """
    使用foolbox官方库生成对抗样本
    Args:
        model: 基础模型
        dataset: 数据集
        attack_name: 攻击方法名称，支持 'fgsm', 'pgd', 'deepfool', 'bim'
        eps: 扰动大小
        device: 设备
        save_path: 保存路径
        num_samples: 生成样本数量
    Returns:
        adv_images: 对抗样本
        labels: 真实标签
        success_mask: 成功攻击的标记
    """
    model.eval()
    
    # 创建foolbox模型
    fmodel = fb.PyTorchModel(model, bounds=(0, 1))
    
    # 创建DataLoader，打乱数据
    loader = DataLoader(dataset, batch_size=100, shuffle=True)
    
    # 根据攻击名称选择foolbox攻击方法
    if attack_name == 'fgsm':
        # FGSM: eps=0.3 (原论文参数)
        attack = fb.attacks.LinfFastGradientAttack()
        eps_value = eps
    elif attack_name == 'pgd':
        # PGD: eps=0.3, steps=10 (原论文参数)
        attack = fb.attacks.LinfProjectedGradientDescentAttack()
        eps_value = eps
    elif attack_name == 'deepfool':
        # DeepFool: steps=50, 不限制eps
        attack = fb.attacks.L2DeepFoolAttack()
        eps_value = None  # DeepFool不限制扰动大小
    elif attack_name == 'bim':
        # BIM: eps=0.3, steps=10, step_size=eps/4 (原论文参数)
        attack = fb.attacks.LinfBasicIterativeAttack()
        eps_value = eps
    else:
        raise ValueError(f"Unsupported attack: {attack_name}")
    
    adv_images = []
    labels = []
    success_mask = []
    
    print(f"Generating {attack_name.upper()} adversarial samples (eps={eps}, target={num_samples})...")
    
    for images, targets in tqdm(loader, desc=f'{attack_name.upper()}'):
        if len(adv_images) >= num_samples:
            break
            
        images = images.to(device)
        targets = targets.to(device)
        
        # 生成对抗样本
        if attack_name == 'deepfool':
            adv, _, is_adv = attack(fmodel, images, targets, epsilons=None)
        else:
            adv, _, is_adv = attack(fmodel, images, targets, epsilons=eps_value)
        
        # 检查攻击是否成功
        with torch.no_grad():
            original_preds = model(images).argmax(dim=1)
            adv_preds = model(adv).argmax(dim=1)
            success = (original_preds == targets) & (adv_preds != targets)
        
        # 只保存成功攻击的样本
        successful_indices = success.nonzero(as_tuple=True)[0]
        for idx in successful_indices:
            if len(adv_images) >= num_samples:
                break
            adv_images.append(adv[idx].cpu())
            labels.append(targets[idx].cpu())
            success_mask.append(torch.tensor(True))
    
    adv_images = torch.stack(adv_images)
    labels = torch.tensor([l.item() for l in labels])
    success_mask = torch.stack(success_mask)
    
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

def generate_adversarial_samples_torchattacks(model, dataset, attack_name, eps=0.3, device='cuda', save_path=None, num_samples=1000):
    """
    使用torchattacks库生成对抗样本
    Args:
        model: 基础模型
        dataset: 数据集
        attack_name: 攻击方法名称，支持 'fgsm', 'pgd', 'bim', 'autoattack'
        eps: 扰动大小
        device: 设备
        save_path: 保存路径
        num_samples: 生成样本数量
    Returns:
        adv_images: 对抗样本
        labels: 真实标签
        success_mask: 成功攻击的标记
    """
    model.eval()

    loader = DataLoader(dataset, batch_size=100, shuffle=True)

    if attack_name == 'autoattack':
        attack = torchattacks.AutoAttack(model, norm='Linf', eps=eps, version='standard', n_classes=10)
    elif attack_name == 'fgsm':
        attack = torchattacks.FGSM(model, eps=eps)
    elif attack_name == 'pgd':
        attack = torchattacks.PGD(model, eps=eps, alpha=0.03, steps=10, random_start=True)
    elif attack_name == 'bim':
        attack = torchattacks.BIM(model, eps=eps, alpha=0.01, steps=10)
    else:
        raise ValueError(f"Unsupported attack: {attack_name}")

    adv_images = []
    labels = []
    success_mask = []

    print(f"Generating {attack_name.upper()} adversarial samples (eps={eps}, target={num_samples})...")

    for images, targets in tqdm(loader, desc=f'{attack_name.upper()}'):
        if len(adv_images) >= num_samples:
            break

        images = images.to(device)
        targets = targets.to(device)

        adv = attack(images, targets)

        with torch.no_grad():
            original_preds = model(images).argmax(dim=1)
            adv_preds = model(adv).argmax(dim=1)
            success = (original_preds == targets) & (adv_preds != targets)

        # 只保存成功攻击的样本
        successful_indices = success.nonzero(as_tuple=True)[0]
        for idx in successful_indices:
            if len(adv_images) >= num_samples:
                break
            adv_images.append(adv[idx].cpu())
            labels.append(targets[idx].cpu())
            success_mask.append(torch.tensor(True))

    adv_images = torch.stack(adv_images)
    labels = torch.tensor([l.item() for l in labels])
    success_mask = torch.stack(success_mask)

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

def generate_all_attacks(model, dataset, attacks=['fgsm', 'pgd', 'deepfool', 'bim', 'autoattack'], eps=0.3, device='cuda', save_dir='adv_samples_all', num_samples=1000):
    """
    生成所有攻击方法的对抗样本
    Args:
        model: 基础模型
        dataset: 数据集
        attacks: 攻击方法列表
        eps: 扰动大小
        device: 设备
        save_dir: 保存目录
        num_samples: 每种攻击生成的样本数量
    """
    torchattacks_attacks = ['fgsm', 'pgd', 'bim', 'autoattack']

    for attack_name in attacks:
        save_path = f"{save_dir}/{attack_name}_eps{eps}.pth"

        if os.path.exists(save_path):
            print(f"Found existing {attack_name} adversarial samples at {save_path}, skipping...")
            continue

        if attack_name == 'deepfool':
            adv_images, labels, success_mask = generate_adversarial_samples_foolbox(
                model, dataset, attack_name, eps=eps, device=device, save_path=save_path, num_samples=num_samples
            )
        elif attack_name in torchattacks_attacks:
            adv_images, labels, success_mask = generate_adversarial_samples_torchattacks(
                model, dataset, attack_name, eps=eps, device=device, save_path=save_path, num_samples=num_samples
            )
        else:
            print(f"Unsupported attack: {attack_name}, skipping...")
            continue

        print(f"{attack_name.upper()} - Generated {len(adv_images)} samples")

if __name__ == '__main__':
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = MNIST(root='./data', train=False, download=True, transform=transform)

    # 创建ResNet-18模型（适用于MNIST）
    model = get_resnet18_mnist().to('cuda')

    # 加载预训练模型
    model_path = 'models/resnet18_model.pth'
    if os.path.exists(model_path):
        print(f"Loading model from {model_path}...")
        model.load_state_dict(torch.load(model_path, map_location='cuda'))
    else:
        print(f"Model not found at {model_path}!")
        exit()

    model.eval()

    attacks = ['fgsm', 'pgd', 'deepfool', 'bim', 'autoattack']
    eps = 0.3
    num_samples = 1000
    save_dir = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\adv_samples_all'

    print(f"Generating {num_samples} adversarial samples per attack for MNIST test set...")
    generate_all_attacks(model, test_dataset, attacks=attacks, eps=eps, device='cuda', save_dir=save_dir, num_samples=num_samples)

    print("\nAll adversarial samples generated successfully!")