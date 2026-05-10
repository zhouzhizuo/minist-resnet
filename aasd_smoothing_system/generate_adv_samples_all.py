
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
import numpy as np
import os
from torchvision.models import resnet18
import torchattacks

def get_resnet18_mnist():
    """获取适用于MNIST的ResNet-18模型"""
    model = resnet18(pretrained=False)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 10)
    return model

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    test_dataset = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    model = get_resnet18_mnist()
    model.load_state_dict(torch.load('./models/resnet18_model.pth', map_location=device))
    model = model.to(device)
    model.eval()

    output_dir = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\adv_samples_all'
    os.makedirs(output_dir, exist_ok=True)

    num_samples = 1000
    test_loader = DataLoader(test_dataset, batch_size=num_samples, shuffle=False)

    images, labels = next(iter(test_loader))
    images = images.to(device)
    labels = labels.to(device)

    print(f'Selected first {num_samples} samples from test set')
    print(f'Images shape: {images.shape}')
    print(f'Labels shape: {labels.shape}')

    with torch.no_grad():
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        original_correct = (predicted == labels).cpu()

    clean_images_tensor = images.cpu()
    clean_labels_tensor = labels.cpu()

    clean_save_path = os.path.join(output_dir, 'clean.pth')
    torch.save({
        'images': clean_images_tensor,
        'labels': clean_labels_tensor,
        'original_preds': predicted.cpu()
    }, clean_save_path)
    print(f'Saved clean samples to {clean_save_path}')

    attack_list = ['fgsm', 'bim', 'deepfool', 'pgd', 'autoattack']
    eps_params = {'fgsm': 0.3, 'bim': 0.3, 'pgd': 0.3, 'autoattack': 0.1}

    for attack_name in attack_list:
        print(f'\nGenerating {attack_name} adversarial examples...')

        if attack_name == 'fgsm':
            attack = torchattacks.FGSM(model, eps=eps_params['fgsm'])
        elif attack_name == 'bim':
            attack = torchattacks.BIM(model, eps=eps_params['bim'], alpha=0.01, steps=10)
        elif attack_name == 'deepfool':
            attack = torchattacks.DeepFool(model, overshoot=0.02, steps=10)
        elif attack_name == 'pgd':
            attack = torchattacks.PGD(model, eps=eps_params['pgd'], alpha=0.01, steps=10, random_start=True)
        elif attack_name == 'autoattack':
            attack = torchattacks.AutoAttack(model, eps=eps_params['autoattack'], version='standard')

        adv_images = attack(images, labels)
        adv_images_tensor = adv_images.cpu()
        true_labels_tensor = labels.cpu()

        with torch.no_grad():
            adv_outputs = model(adv_images)
            _, adv_predicted = torch.max(adv_outputs.data, 1)
            attack_success = (adv_predicted != labels).cpu()
            original_preds = predicted.cpu()

        save_path = os.path.join(output_dir, f'{attack_name}.pth')
        torch.save({
            'adv_images': adv_images_tensor,
            'true_labels': true_labels_tensor,
            'original_preds': original_preds,
            'adv_preds': adv_predicted.cpu(),
            'attack_success': attack_success
        }, save_path)
        print(f'Saved {attack_name} samples to {save_path}')
        print(f'  Shape: {adv_images_tensor.shape}')
        print(f'  Attack success count: {attack_success.sum().item()}/{len(attack_success)}')

    print(f'\nAll samples generated successfully!')
    print(f'Output directory: {output_dir}')

if __name__ == '__main__':
    main()
