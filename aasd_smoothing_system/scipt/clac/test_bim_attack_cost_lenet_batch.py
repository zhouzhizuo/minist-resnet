import torch
import torch.nn as nn
import numpy as np
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from attacks.bim import FoolboxBIMAttack
#计算训练用攻击成本
# 创建保存目录
output_dir = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\cost_train'
os.makedirs(output_dir, exist_ok=True)
print(f"Output directory: {output_dir}")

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


model = get_resnet18_mnist().to('cuda')

try:
    model.load_state_dict(torch.load(r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\models\resnet18_model.pth', map_location='cuda'))
    print("ResNet-18 model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

model.eval()

# 加载对抗样本
detector_samples_dir = r'D:\aaa_graduate_design\defense\+\aasd_smoothing_system\detector_samples'
samples_files = [f for f in os.listdir(detector_samples_dir) if f.endswith('.pth')]
print(f"Found sample files: {samples_files}")

# Linfinity BIM攻击器 (原论文参数)
bim_linf = FoolboxBIMAttack(
    model,
    norm='linf',
    eps=0.3,
    stepsize=0.0006,
    iterations=500,
    random_start=False,
    return_early=True,
    device='cuda'
)

# L2 BIM攻击器 (原论文参数)
bim_l2 = FoolboxBIMAttack(
    model,
    norm='l2',
    eps=0.1,
    stepsize=0.0002,
    iterations=500,
    random_start=False,
    return_early=True,
    device='cuda'
)

batch_size = 100

for sample_file in samples_files:
    print(f"\n{'='*60}")
    print(f"Processing: {sample_file}")
    print('='*60)

    data = torch.load(os.path.join(detector_samples_dir, sample_file), map_location='cuda')

    if 'adv_images' in data and 'labels' in data:
        images = data['adv_images']
        labels = data['labels']
    elif 'clean_images' in data and 'labels' in data:
        images = data['clean_images']
        labels = data['labels']
    else:
        print(f"Unknown data format in {sample_file}")
        continue

    print(f"Total samples: {len(images)}")

    # Linfinity BIM攻击
    linf_costs = []
    linf_success = 0

    print("\nRunning Linfinity BIM attack...")
    for i in range(0, len(images), batch_size):
        batch_images = images[i:i+batch_size].to('cuda')
        batch_labels = labels[i:i+batch_size].to('cuda')

        # 获取模型的原始预测类别
        with torch.no_grad():
            original_outputs = model(batch_images)
            original_preds = original_outputs.argmax(dim=1)

        _, successes, costs = bim_linf(batch_images, batch_labels, original_pred=original_preds)

        # 处理结果
        for j in range(len(successes)):
            if successes[j]:
                linf_costs.append(costs[j].item())
                linf_success += 1
            else:
                linf_costs.append(500)  # 攻击失败时使用上限值

        processed = min(i + batch_size, len(images))
        print(f"  Processed {processed}/{len(images)}, Success: {linf_success}")

    # L2 BIM攻击
    l2_costs = []
    l2_success = 0

    print("\nRunning L2 BIM attack...")
    for i in range(0, len(images), batch_size):
        batch_images = images[i:i+batch_size].to('cuda')
        batch_labels = labels[i:i+batch_size].to('cuda')

        # 获取模型的原始预测类别
        with torch.no_grad():
            original_outputs = model(batch_images)
            original_preds = original_outputs.argmax(dim=1)

        _, successes, costs = bim_l2(batch_images, batch_labels, original_pred=original_preds)

        # 处理结果
        for j in range(len(successes)):
            if successes[j]:
                l2_costs.append(costs[j].item())
                l2_success += 1
            else:
                l2_costs.append(500)  # 攻击失败时使用上限值

        processed = min(i + batch_size, len(images))
        print(f"  Processed {processed}/{len(images)}, Success: {l2_success}")

    # 保存结果
    base_name = os.path.splitext(sample_file)[0]

    # 保存Linfinity BIM结果
    linf_output_file = os.path.join(output_dir, f'{base_name}_linf_bim.txt')
    with open(linf_output_file, 'w') as f:
        for cost in linf_costs:
            f.write(f"{cost}\n")
    print(f"Linfinity BIM costs saved to: {linf_output_file}")

    # 保存L2 BIM结果
    l2_output_file = os.path.join(output_dir, f'{base_name}_l2_bim.txt')
    with open(l2_output_file, 'w') as f:
        for cost in l2_costs:
            f.write(f"{cost}\n")
    print(f"L2 BIM costs saved to: {l2_output_file}")

    # 打印结果
    print(f"\n=== Linfinity BIM Attack Results ===")
    print(f"Success: {linf_success}/{len(images)} ({100*linf_success/len(images):.1f}%)")
    if linf_costs:
        valid_costs = [c for c in linf_costs if c < 500]
        if valid_costs:
            print(f"Average attack cost: {np.mean(valid_costs):.2f}")
            print(f"Min cost: {min(valid_costs)}, Max cost: {max(valid_costs)}")
        else:
            print("No successful attacks")

    print(f"\n=== L2 BIM Attack Results ===")
    print(f"Success: {l2_success}/{len(images)} ({100*l2_success/len(images):.1f}%)")
    if l2_costs:
        valid_costs = [c for c in l2_costs if c < 500]
        if valid_costs:
            print(f"Average attack cost: {np.mean(valid_costs):.2f}")
            print(f"Min cost: {min(valid_costs)}, Max cost: {max(valid_costs)}")
        else:
            print("No successful attacks")

print(f"\n{'='*60}")
print("All processing completed!")
print(f"Results saved to: {output_dir}")
