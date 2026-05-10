
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torchvision.models import resnet18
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

def main():
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # 数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    # 加载MNIST测试集
    test_dataset = datasets.MNIST(
        root='../data',
        train=False,
        download=True,
        transform=transform
    )

    # 加载模型
    model = get_resnet18_mnist()
    model.load_state_dict(torch.load('models/resnet18_model.pth', map_location=device))
    model = model.to(device)
    model.eval()

    # 设置输出目录
    output_dir = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\adv_samples\test_eps0.3'
    os.makedirs(output_dir, exist_ok=True)

    # 攻击类型列表
    attack_list = ['fgsm', 'bim', 'deepfool', 'pgd', 'autoattack']

    # 每种攻击生成1000个样本
    num_samples_per_attack = 1000

    for attack_name in attack_list:
        print(f'\nGenerating {attack_name} adversarial examples...')
        
        # 收集成功的对抗样本
        adv_images_list = []
        clean_images_list = []
        true_labels_list = []
        
        # 使用更大的batch和随机采样
        test_loader = DataLoader(test_dataset, batch_size=100, shuffle=True)
        
        # 根据攻击类型确定eps值
        eps_value = 0.3 if attack_name != 'autoattack' else 0.1
        
        # 初始化攻击器
        if attack_name == 'fgsm':
            attack = torchattacks.FGSM(model, eps=0.3)
        elif attack_name == 'bim':
            attack = torchattacks.BIM(model, eps=0.3, alpha=0.01, steps=10)
        elif attack_name == 'deepfool':
            attack = torchattacks.DeepFool(model, steps=10, overshoot=0.02)
        elif attack_name == 'pgd':
            attack = torchattacks.PGD(model, eps=0.3, alpha=0.01, steps=10, random_start=True)
        elif attack_name == 'autoattack':
            attack = torchattacks.AutoAttack(model, eps=0.1, version='standard')
        
        # 生成对抗样本
        for images, labels in test_loader:
            if len(adv_images_list) &gt;= num_samples_per_attack:
                break
                
            images = images.to(device)
            labels = labels.to(device)
            
            # 先筛选模型正确分类的样本
            with torch.no_grad():
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                correct_mask = (predicted == labels)
                correct_images = images[correct_mask]
                correct_labels = labels[correct_mask]
            
            if len(correct_images) == 0:
                continue
            
            # 生成对抗样本
            adv_images = attack(correct_images, correct_labels)
            
            # 验证对抗样本的有效性
            with torch.no_grad():
                adv_outputs = model(adv_images)
                _, adv_predicted = torch.max(adv_outputs.data, 1)
                success_mask = (adv_predicted != correct_labels)
            
            # 只保存成功的对抗样本
            successful_adv = adv_images[success_mask]
            successful_clean = correct_images[success_mask]
            successful_labels = correct_labels[success_mask]
            
            # 添加到列表
            for i in range(len(successful_adv)):
                if len(adv_images_list) &gt;= num_samples_per_attack:
                    break
                adv_images_list.append(successful_adv[i].cpu())
                clean_images_list.append(successful_clean[i].cpu())
                true_labels_list.append(successful_labels[i].cpu())
            
            print(f'  Collected {len(adv_images_list)}/{num_samples_per_attack} samples')
        
        # 转换为张量
        adv_images_tensor = torch.stack(adv_images_list)
        clean_images_tensor = torch.stack(clean_images_list)
        true_labels_tensor = torch.tensor(true_labels_list)
        
        # 保存对抗样本（AutoAttack使用eps0.1）
        eps_suffix = '0.1' if attack_name == 'autoattack' else '0.3'
        save_path = os.path.join(output_dir, f'{attack_name}_eps{eps_suffix}.pth')
        torch.save({
            'adv_images': adv_images_tensor,
            'clean_images': clean_images_tensor,
            'true_labels': true_labels_tensor
        }, save_path)
        
        print(f'Saved {len(adv_images_list)} {attack_name} examples to {save_path}')
        
        # 验证保存的样本
        check_data = torch.load(save_path)
        print(f'  Saved adv_images shape: {check_data["adv_images"].shape}')
        print(f'  Saved clean_images shape: {check_data["clean_images"].shape}')
        print(f'  Saved true_labels shape: {check_data["true_labels"].shape}')

    # 生成干净样本（作为基准）
    print('\nGenerating clean examples...')
    clean_images_list = []
    clean_labels_list = []
    
    test_loader = DataLoader(test_dataset, batch_size=100, shuffle=True)
    for images, labels in test_loader:
        if len(clean_images_list) &gt;= num_samples_per_attack:
            break
            
        images = images.to(device)
        labels = labels.to(device)
        
        with torch.no_grad():
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            correct_mask = (predicted == labels)
            correct_images = images[correct_mask]
            correct_labels = labels[correct_mask]
        
        for i in range(len(correct_images)):
            if len(clean_images_list) &gt;= num_samples_per_attack:
                break
            clean_images_list.append(correct_images[i].cpu())
            clean_labels_list.append(correct_labels[i].cpu())
    
    clean_images_tensor = torch.stack(clean_images_list)
    clean_labels_tensor = torch.tensor(clean_labels_list)
    
    clean_save_path = os.path.join(output_dir, 'clean_eps0.3.pth')
    torch.save({
        'images': clean_images_tensor,
        'labels': clean_labels_tensor
    }, clean_save_path)
    
    print(f'Saved {len(clean_images_list)} clean examples to {clean_save_path}')
    print(f'  Saved images shape: {clean_images_tensor.shape}')
    print(f'  Saved labels shape: {clean_labels_tensor.shape}')

    print(f'\nAll adversarial examples generated successfully!')
    print(f'Output directory: {output_dir}')

if __name__ == '__main__':
    main()

