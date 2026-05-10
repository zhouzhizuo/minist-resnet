import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
import numpy as np
from tqdm import tqdm
import os
import torchattacks
#生成基分类器的训练用对抗样本，不知道为什么原来的改不了
def generate_adversarial_samples_torchattacks(model, dataset, attack_name, device='cuda', save_path=None):
    """
    使用原论文参数生成训练用对抗样本
    Args:
        model: 基础模型
        dataset: 数据集
        attack_name: 攻击方法名称
        device: 设备
        save_path: 保存路径
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=100, shuffle=False)

    # 使用原论文参数 (Attack as Defense, ISSTA'21)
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

    print(f"Generating {attack_name.upper()} adversarial samples (paper params)...")

    max_samples = 250
    collected_samples = 0
    pbar = tqdm(total=max_samples, desc=f'{attack_name.upper()} - Collected samples')

    for images, targets in loader:
        if collected_samples >= max_samples:
            break

        images = images.to(device)
        targets = targets.to(device)

        with torch.no_grad():
            original_preds = model(images).argmax(dim=1)
            original_correct = (original_preds == targets)

        correct_images = images[original_correct]
        correct_targets = targets[original_correct]

        if len(correct_images) == 0:
            continue

        adv = attack(correct_images, correct_targets)

        with torch.no_grad():
            adv_preds = model(adv).argmax(dim=1)
            attack_success = (adv_preds != correct_targets)

        success_images = adv[attack_success]
        success_labels = correct_targets[attack_success]
        success_masks = attack_success[attack_success]

        remaining = max_samples - collected_samples
        if len(success_images) > remaining:
            success_images = success_images[:remaining]
            success_labels = success_labels[:remaining]
            success_masks = success_masks[:remaining]

        adv_images.append(success_images.cpu())
        labels.append(success_labels.cpu())
        success_mask.append(success_masks.cpu())

        collected_samples += len(success_images)
        pbar.update(len(success_images))

        if collected_samples >= max_samples:
            break

    pbar.close()
    if collected_samples < max_samples:
        print(f"Warning: Only collected {collected_samples}/{max_samples} samples")

    if adv_images:
        adv_images = torch.cat(adv_images)
        labels = torch.cat(labels)
        success_mask = torch.cat(success_mask)
    else:
        adv_images = torch.tensor([])
        labels = torch.tensor([])
        success_mask = torch.tensor([])

    print(f"Selected {len(adv_images)} successfully attacked samples")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({
            'adv_images': adv_images,
            'labels': labels,
            'success_mask': success_mask,
            'attack_name': attack_name,
            'eps': 0.3 if attack_name in ['fgsm', 'bim'] else 'N/A'
        }, save_path)
        print(f"Adversarial samples saved to {save_path}")

    return adv_images, labels, success_mask

def generate_clean_samples(model, dataset, num_samples=1000, device='cuda', save_path=None):
    """生成干净样本"""
    model.eval()
    loader = DataLoader(dataset, batch_size=100, shuffle=False)

    clean_images = []
    labels = []

    print(f"Generating {num_samples} clean samples...")

    for images, targets in tqdm(loader, desc='Clean samples'):
        images = images.to(device)
        targets = targets.to(device)

        with torch.no_grad():
            preds = model(images).argmax(dim=1)
            correct = (preds == targets)

        correct_images = images[correct]
        correct_labels = targets[correct]

        clean_images.append(correct_images.cpu())
        labels.append(correct_labels.cpu())

        total_collected = sum(len(img) for img in clean_images)
        if total_collected >= num_samples:
            break

    clean_images = torch.cat(clean_images)[:num_samples]
    labels = torch.cat(labels)[:num_samples]

    print(f"Selected {len(clean_images)} correctly classified samples")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({
            'clean_images': clean_images,
            'labels': labels
        }, save_path)
        print(f"Clean samples saved to {save_path}")

    return clean_images, labels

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
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = MNIST(root='./data', train=True, download=True, transform=transform)

    model = get_resnet18_mnist().to('cuda')

    model_path = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\models\resnet18_model.pth'
    if os.path.exists(model_path):
        print(f"Loading model from {model_path}...")
        model.load_state_dict(torch.load(model_path, map_location='cuda'))
    else:
        print(f"Model not found at {model_path}, please train model first!")
        exit()

    save_dir = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\detector_samples'
    print(f"\nSaving samples to: {save_dir}")
    print("="*60)
    print("Generating samples with original paper parameters...")
    print("="*60)
    print("\nAttacks: FGSM(eps=0.3), BIM(eps=0.3, alpha=0.03, steps=10), CW, JSMA")
    print("Each attack: 250 successful samples")
    print("Clean samples: 1000")
    print("="*60)

    detector_attacks = ['fgsm', 'bim', 'cw', 'jsma']
    for attack_name in detector_attacks:
        save_path = f"{save_dir}/{attack_name}_eps0.3.pth"
        if os.path.exists(save_path):
            print(f"Found existing {attack_name} samples at {save_path}, skipping...")
            continue
        generate_adversarial_samples_torchattacks(model, train_dataset, attack_name, device='cuda', save_path=save_path)

    clean_save_path = f"{save_dir}/clean_samples.pth"
    if not os.path.exists(clean_save_path):
        generate_clean_samples(model, train_dataset, num_samples=1000, device='cuda', save_path=clean_save_path)
    else:
        print(f"Found existing clean samples at {clean_save_path}, skipping...")

    print("\n" + "="*60)
    print("All detector training samples generated successfully!")
    print(f"Location: {save_dir}/")
    print(f"  - fgsm_eps0.3.pth (250 successful FGSM attacks, eps=0.3)")
    print(f"  - bim_eps0.3.pth (250 successful BIM attacks, eps=0.3)")
    print(f"  - cw_eps0.3.pth (250 successful CW attacks)")
    print(f"  - jsma_eps0.3.pth (250 successful JSMA attacks)")
    print(f"  - clean_samples.pth (1000 correctly classified samples)")