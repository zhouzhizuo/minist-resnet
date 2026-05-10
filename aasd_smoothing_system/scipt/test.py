import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST, CIFAR10
from main import TwoLayerDefenseSystem
from attacks.attack_methods import AttackMethods
from generate_adv_samples import load_adversarial_samples
import numpy as np
from tqdm import tqdm
import os

# 训练基础模型
def train_base_model(model, train_loader, epochs=5, lr=0.001, device='cuda'):
    """
    训练基础模型（标准训练，无高斯噪声）
    Args:
        model: 要训练的模型
        train_loader: 训练数据加载器
        epochs: 训练轮数
        lr: 学习率
        device: 设备
    Returns:
        model: 训练好的模型
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    print("Training base model (standard training without Gaussian noise)...")
    for epoch in range(epochs):
        running_loss = 0.0
        model.train()
        for images, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}'):
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        print(f"Epoch {epoch+1}, Loss: {running_loss / len(train_loader):.4f}")
    
    return model

# 训练基础模型（带高斯噪声）
def train_base_model_with_noise(model, train_loader, epochs=5, lr=0.001, sigma=0.25, device='cuda'):
    """
    训练基础模型（带高斯噪声训练）
    Args:
        model: 要训练的模型
        train_loader: 训练数据加载器
        epochs: 训练轮数
        lr: 学习率
        sigma: 高斯噪声标准差
        device: 设备
    Returns:
        model: 训练好的模型
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    print(f"Training base model with Gaussian noise (sigma={sigma})...")
    for epoch in range(epochs):
        running_loss = 0.0
        model.train()
        for images, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}'):
            images = images.to(device)
            labels = labels.to(device)
            
            # 添加高斯噪声
            noise = torch.randn_like(images) * sigma
            noisy_images = torch.clamp(images + noise, 0.0, 1.0)
            
            optimizer.zero_grad()
            outputs = model(noisy_images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        print(f"Epoch {epoch+1}, Loss: {running_loss / len(train_loader):.4f}")
    
    return model

# 保存模型
def save_model(model, path):
    """
    保存模型
    Args:
        model: 要保存的模型
        path: 保存路径
    """
    torch.save(model.state_dict(), path)
    print(f"Model saved to {path}")

# 加载模型
def load_model(model, path, device='cuda'):
    """
    加载模型
    Args:
        model: 模型架构
        path: 模型路径
        device: 设备
    Returns:
        model: 加载好的模型
    """
    model.load_state_dict(torch.load(path, map_location=device))
    print(f"Model loaded from {path}")
    return model

# 测试系统性能
def test_defense_system(use_noise_training=False, model_path='models/base_model.pth', attack_methods_list=['fgsm', 'pgd', 'deepfool', 'bim']):
    """
    测试防御系统的性能
    Args:
        use_noise_training: 是否使用高斯噪声训练
        model_path: 模型保存/加载路径
        attack_methods_list: 要测试的攻击方法列表
    """
    # 加载MNIST数据集
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = MNIST(root='./data', train=False, download=True, transform=transform)
    
    # 创建DataLoader
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # 创建模型
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(28*28, 128),
        nn.ReLU(),
        nn.Linear(128, 10)
    ).to('cuda')
    
    # 检查模型是否已存在
    if os.path.exists(model_path):
        print(f"Found existing model at {model_path}, loading...")
        model = load_model(model, model_path, 'cuda')
    else:
        print(f"No existing model found, training new model...")
        # 创建模型保存目录
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        # 训练模型
        if use_noise_training:
            model = train_base_model_with_noise(model, train_loader, epochs=5, lr=0.001, sigma=0.25, device='cuda')
        else:
            model = train_base_model(model, train_loader, epochs=5, lr=0.001, device='cuda')
        
        # 保存模型
        save_model(model, model_path)
    
    # 测试正常样本
    print("\n" + "="*50)
    print("Testing on benign samples...")
    print("="*50)
    system = TwoLayerDefenseSystem(model, num_classes=10, sigma=0.25)
    
    # 训练检测器（使用训练集的正常样本）
    print("Training AASD detector...")
    train_subset = torch.utils.data.Subset(train_dataset, range(0, 5000))
    small_train_loader = DataLoader(train_subset, batch_size=500, shuffle=True)
    
    # 计算正常样本的攻击迭代次数
    benign_iterations = []
    for images, labels in tqdm(small_train_loader, desc='Processing benign samples'):
        images = images.to('cuda')
        labels = labels.to('cuda')
        iterations = system.attack_methods.calculate_attack_iterations(images, labels, 'bim')
        benign_iterations.extend(iterations)
    
    # 训练检测器（只使用正常样本）
    system.aasd_detector.fit(benign_iterations, [])
    
    # 测试正常样本
    benign_correct = 0
    benign_total = 0
    benign_abstain = 0
    
    for images, labels in tqdm(test_loader, desc='Testing benign samples'):
        images = images.to('cuda')
        labels = labels.to('cuda')
        
        results = system.defend_batch(images, n=1000)
        
        for i, result in enumerate(results):
            if result['is_abnormal']:
                benign_abstain += 1
            elif result['prediction'] == labels[i].item():
                benign_correct += 1
            benign_total += 1
    
    print(f"\nBenign samples - Accuracy: {benign_correct / benign_total:.4f}, Abstain rate: {benign_abstain / benign_total:.4f}")
    
    # 测试每种攻击方法
    for attack_name in attack_methods_list:
        print("\n" + "="*50)
        print(f"Testing on {attack_name.upper()} adversarial samples...")
        print("="*50)
        
        # 加载对抗样本
        adv_path = f'adv_samples/test/{attack_name}_eps0.1.pth'
        if not os.path.exists(adv_path):
            print(f"Adversarial samples not found at {adv_path}, please generate them first!")
            continue
        
        adv_images, adv_labels, success_mask = load_adversarial_samples(adv_path)
        print(f"Loaded {len(adv_images)} adversarial samples, success rate: {success_mask.float().mean().item():.4f}")
        
        # 创建adversarial样本的DataLoader
        adv_dataset = TensorDataset(adv_images, adv_labels)
        adv_loader = DataLoader(adv_dataset, batch_size=32, shuffle=False)
        
        # 测试adversarial样本
        adv_correct = 0
        adv_total = 0
        adv_detected = 0
        
        for images, labels in tqdm(adv_loader, desc=f'Testing {attack_name.upper()}'):
            images = images.to('cuda')
            labels = labels.to('cuda')
            
            results = system.defend_batch(images, n=1000)
            
            for i, result in enumerate(results):
                if result['is_abnormal']:
                    adv_detected += 1
                elif result['prediction'] == labels[i].item():
                    adv_correct += 1
                adv_total += 1
        
        print(f"\n{attack_name.upper()} adversarial samples - Detection rate: {adv_detected / adv_total:.4f}, Accuracy: {adv_correct / adv_total:.4f}")

if __name__ == '__main__':
    # 可以选择是否使用高斯噪声训练
    # use_noise_training = True  # 使用高斯噪声训练
    use_noise_training = False  # 标准训练
    
    # 要测试的攻击方法列表
    attack_methods_list = ['fgsm', 'pgd', 'deepfool', 'bim']
    
    test_defense_system(use_noise_training=use_noise_training, model_path='models/base_model.pth', attack_methods_list=attack_methods_list)
