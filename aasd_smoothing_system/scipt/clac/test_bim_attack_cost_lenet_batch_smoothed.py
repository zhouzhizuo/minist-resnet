import torch
import torch.nn as nn
import numpy as np
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from attacks.bim import FoolboxBIMAttack
from scipy.stats import norm
from statsmodels.stats.proportion import proportion_confint
from math import ceil


class Smooth(object):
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
        """
        直接返回最大计数的类别（多数投票）
        """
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


output_dir = 'cost_train_smoothed'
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
    model.load_state_dict(torch.load('models/resnet18_model.pth', map_location='cuda'))
    print("ResNet-18 model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

model.eval()

sigma = 0.25
num_classes = 10
smooth_classifier = Smooth(model, num_classes, sigma)
print(f"Created smoothed classifier with sigma = {sigma}")

detector_samples_dir = 'detector_samples_smoothed'
samples_files = [f for f in os.listdir(detector_samples_dir) if f.endswith('.pth')]
print(f"Found sample files: {samples_files}")

bim_linf = FoolboxBIMAttack(
    model,
    norm='linf',
    eps=0.3,
    stepsize=0.0006,
    iterations=500,
    random_start=False,
    return_early=True,
    device='cuda',
    smooth_classifier=smooth_classifier,
    use_smooth_grad=True
)

bim_l2 = FoolboxBIMAttack(
    model,
    norm='l2',
    eps=0.1,
    stepsize=0.0002,
    iterations=500,
    random_start=False,
    return_early=True,
    device='cuda',
    smooth_classifier=smooth_classifier,
    use_smooth_grad=True
)

batch_size = 100
smooth_n = 100
smooth_alpha = 0.01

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

    def get_smooth_prediction(img, tgt):
        pred = smooth_classifier.predict(img, n=smooth_n, alpha=smooth_alpha, batch_size=100)
        return pred == tgt.item()

    linf_costs = []
    linf_success = 0

    print("\nRunning Linfinity BIM attack (smoothed classifier)...")
    for i in range(0, len(images), batch_size):
        batch_images = images[i:i+batch_size].to('cuda')
        batch_labels = labels[i:i+batch_size].to('cuda')

        # 使用平滑分类器获取原始预测（与攻击成功判断一致）
        original_smooth_preds = []
        for img in batch_images:
            pred = smooth_classifier.predict(img, n=smooth_n, alpha=smooth_alpha, batch_size=100)
            original_smooth_preds.append(pred)
        original_smooth_preds = torch.tensor(original_smooth_preds, device='cuda')

        _, successes, costs = bim_linf(batch_images, batch_labels, original_pred=original_smooth_preds)

        for j in range(len(successes)):
            if successes[j]:
                linf_costs.append(costs[j].item())
                linf_success += 1
            else:
                linf_costs.append(500)

        processed = min(i + batch_size, len(images))
        print(f"  Processed {processed}/{len(images)}, Success: {linf_success}")

    l2_costs = []
    l2_success = 0

    print("\nRunning L2 BIM attack (smoothed classifier)...")
    for i in range(0, len(images), batch_size):
        batch_images = images[i:i+batch_size].to('cuda')
        batch_labels = labels[i:i+batch_size].to('cuda')

        # 使用平滑分类器获取原始预测（与攻击成功判断一致）
        original_smooth_preds = []
        for img in batch_images:
            pred = smooth_classifier.predict(img, n=smooth_n, alpha=smooth_alpha, batch_size=100)
            original_smooth_preds.append(pred)
        original_smooth_preds = torch.tensor(original_smooth_preds, device='cuda')

        _, successes, costs = bim_l2(batch_images, batch_labels, original_pred=original_smooth_preds)

        for j in range(len(successes)):
            if successes[j]:
                l2_costs.append(costs[j].item())
                l2_success += 1
            else:
                l2_costs.append(500)

        processed = min(i + batch_size, len(images))
        print(f"  Processed {processed}/{len(images)}, Success: {l2_success}")

    base_name = os.path.splitext(sample_file)[0]

    linf_output_file = os.path.join(output_dir, f'{base_name}_linf_bim.txt')
    with open(linf_output_file, 'w') as f:
        for cost in linf_costs:
            f.write(f"{cost}\n")
    print(f"Linfinity BIM costs saved to: {linf_output_file}")

    l2_output_file = os.path.join(output_dir, f'{base_name}_l2_bim.txt')
    with open(l2_output_file, 'w') as f:
        for cost in l2_costs:
            f.write(f"{cost}\n")
    print(f"L2 BIM costs saved to: {l2_output_file}")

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