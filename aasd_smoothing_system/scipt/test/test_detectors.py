import torch
import torch.nn as nn
import numpy as np
import os
import pickle
from attacks.bim import FoolboxBIMAttack
import sys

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

print("Loading model...", flush=True)
model = LeNet().to('cuda')
model.load_state_dict(torch.load('models/lenet_model.pth', map_location='cuda'))
model.eval()
print("Model loaded!", flush=True)

print("Loading detectors...", flush=True)
detectors_dir = r'D:\aaa_graduate_design\defense\+\aasd_smoothing_system'
knn_l2 = pickle.load(open(os.path.join(detectors_dir, 'detectors_l2', 'knn_detector_l2.pkl'), 'rb'))
zscore_l2 = pickle.load(open(os.path.join(detectors_dir, 'detectors_l2', 'zscore_detector_l2.pkl'), 'rb'))
knn_linf = pickle.load(open(os.path.join(detectors_dir, 'detectors_linf', 'knn_detector_linf.pkl'), 'rb'))
zscore_linf = pickle.load(open(os.path.join(detectors_dir, 'detectors_linf', 'zscore_detector_linf.pkl'), 'rb'))
print("Detectors loaded!", flush=True)

bim_l2 = FoolboxBIMAttack(model, norm='l2', eps=0.3, stepsize=0.05,
                           iterations=500, random_start=False, return_early=True, device='cuda')
bim_linf = FoolboxBIMAttack(model, norm='linf', eps=0.1, stepsize=0.01,
                             iterations=500, random_start=False, return_early=True, device='cuda')

test_dir = r'D:\aaa_graduate_design\defense\+\aasd_smoothing_system\adv_samples\test'
sample_files = [f for f in os.listdir(test_dir) if f.endswith('.pth')]
batch_size = 100

for sample_file in sample_files:
    print(f"\n{'='*60}", flush=True)
    print(f"Processing: {sample_file}", flush=True)
    print('='*60, flush=True)

    data = torch.load(os.path.join(test_dir, sample_file), map_location='cuda')
    images = data['adv_images'][:1000]
    labels = data['labels'][:1000]
    success_mask = data['success_mask'].cpu().numpy()[:1000]
    print(f"Loaded {len(images)} samples, attack success: {success_mask.sum()}", flush=True)

    l2_costs = []
    l2_success = 0
    print("Running L2 attack (batch)...", flush=True)
    for i in range(0, len(images), batch_size):
        batch_images = images[i:i+batch_size].to('cuda')
        batch_labels = labels[i:i+batch_size].to('cuda')
        with torch.no_grad():
            original_preds = model(batch_images).argmax(dim=1)
        _, successes, costs = bim_l2(batch_images, batch_labels, original_pred=original_preds)
        for j in range(len(successes)):
            if successes[j]:
                l2_costs.append(costs[j].item())
                l2_success += 1
            else:
                l2_costs.append(500)
        if (i + batch_size) % 500 == 0 or i + batch_size >= len(images):
            print(f"  L2 progress: {min(i+batch_size, len(images))}/{len(images)}", flush=True)

    linf_costs = []
    linf_success = 0
    print("Running Linf attack (batch)...", flush=True)
    for i in range(0, len(images), batch_size):
        batch_images = images[i:i+batch_size].to('cuda')
        batch_labels = labels[i:i+batch_size].to('cuda')
        with torch.no_grad():
            original_preds = model(batch_images).argmax(dim=1)
        _, successes, costs = bim_linf(batch_images, batch_labels, original_pred=original_preds)
        for j in range(len(successes)):
            if successes[j]:
                linf_costs.append(costs[j].item())
                linf_success += 1
            else:
                linf_costs.append(500)
        if (i + batch_size) % 500 == 0 or i + batch_size >= len(images):
            print(f"  Linf progress: {min(i+batch_size, len(images))}/{len(images)}", flush=True)

    l2_costs = np.array(l2_costs)
    linf_costs = np.array(linf_costs)

    print("\nDetection Results:", flush=True)
    for name, detector, costs in [('KNN_L2', knn_l2, l2_costs), ('Zscore_L2', zscore_l2, l2_costs),
                                   ('KNN_Linf', knn_linf, linf_costs), ('Zscore_Linf', zscore_linf, linf_costs)]:
        if 'KNN' in name:
            pred = detector.predict(np.expand_dims(costs, 1))
        else:
            thrs = detector['thrs_min']
            pred = np.array([1 if c < thrs else 0 for c in costs])

        pred = pred.astype(int)
        anomaly = pred.sum()
        hit = (pred & success_mask).sum()
        false_pos = (pred & ~success_mask).sum()
        miss = (success_mask & ~pred).sum()
        
        # 计算准确率：(模型错误被检测为异常 + 模型正确被检测为正常) / 总数
        model_error = success_mask  # 模型分类错误
        model_correct = ~success_mask  # 模型分类正确
        correct_detection = (pred & model_error).sum() + (~pred & model_correct).sum()
        accuracy = correct_detection / len(pred) * 100

        print(f"  {name}: anomaly={anomaly}, hit={hit}, false_pos={false_pos}, miss={miss}, accuracy={accuracy:.2f}%", flush=True)

print("\n" + "="*60, flush=True)
print("Done!", flush=True)
print("="*60, flush=True)