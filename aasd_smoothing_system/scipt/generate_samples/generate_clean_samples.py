import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader
from torchvision.models import resnet18
import os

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

def generate_clean_samples(dataset='mnist', save_path='adv_samples/test/clean_eps0.1.pth', device='cuda'):
    """
    生成用来测试的干净样本，格式与其他攻击样本保持一致
    """
    transform = transforms.Compose([transforms.ToTensor()])

    if dataset == 'mnist':
        test_dataset = MNIST(root='./data', train=False, download=True, transform=transform)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    loader = DataLoader(test_dataset, batch_size=100, shuffle=False)

    clean_images = []
    labels = []
    success_mask = []

    print("Generating clean samples...")

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        # 重新定义"攻击成功"为"模型分类错误"
        with torch.no_grad():
            preds = model(images).argmax(dim=1)
            success = (preds != targets)  # 攻击成功=模型分类错误

        clean_images.append(images.cpu())
        labels.append(targets.cpu())
        success_mask.append(success.cpu())

    clean_images = torch.cat(clean_images)
    labels = torch.cat(labels)
    success_mask = torch.cat(success_mask)

    # 保存格式与其他攻击样本一致
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        'adv_images': clean_images,
        'labels': labels,
        'success_mask': success_mask,
        'attack_name': 'clean',
        'eps': 0.0
    }, save_path)

    print(f"Clean samples saved to {save_path}")
    print(f"Total samples: {len(clean_images)}")
    print(f"Attack success (model misclassified): {success_mask.float().mean().item():.4f}")

    return clean_images, labels, success_mask

if __name__ == '__main__':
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

    # 生成干净样本
    generate_clean_samples(dataset='mnist', save_path='adv_samples/test/clean_eps0.1.pth', device='cuda')