import torch
import torch.nn as nn
import numpy as np
import os
from attacks.bim import FoolboxBIMAttack

output_dir = 'cost_test'
os.makedirs(output_dir, exist_ok=True)
print(f"Output directory: {output_dir}")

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

model = LeNet().to('cuda')
model.load_state_dict(torch.load('models/lenet_model.pth', map_location='cuda'))
model.eval()
print("LeNet model loaded successfully!")

test_dir = 'adv_samples/test'
samples_files = [f for f in os.listdir(test_dir) if f.endswith('.pth')]
print(f"Found sample files: {samples_files}")

bim_linf = FoolboxBIMAttack(
    model, norm='linf', eps=0.1, stepsize=0.01,
    iterations=500, random_start=False, return_early=True, device='cuda'
)

bim_l2 = FoolboxBIMAttack(
    model, norm='l2', eps=0.3, stepsize=0.05,
    iterations=500, random_start=False, return_early=True, device='cuda'
)

batch_size = 100

for sample_file in samples_files:
    print(f"\n{'='*60}")
    print(f"Processing: {sample_file}")
    print('='*60)

    data = torch.load(os.path.join(test_dir, sample_file), map_location='cuda')
    images = data['adv_images']
    labels = data['labels']
    orig_success_mask = data['success_mask'].cpu().numpy()

    print(f"Total samples: {len(images)}")

    linf_costs = []
    linf_orig_success = []
    linf_success_count = 0

    print("\nRunning Linfinity BIM attack...")
    for i in range(0, len(images), batch_size):
        batch_images = images[i:i+batch_size].to('cuda')
        batch_labels = labels[i:i+batch_size].to('cuda')

        with torch.no_grad():
            original_preds = model(batch_images).argmax(dim=1)

        _, successes, costs = bim_linf(batch_images, batch_labels, original_pred=original_preds)

        for j in range(len(successes)):
            if successes[j]:
                linf_costs.append(costs[j].item())
                linf_success_count += 1
            else:
                linf_costs.append(500)
            linf_orig_success.append(orig_success_mask[i + j])

        processed = min(i + batch_size, len(images))
        print(f"  Processed {processed}/{len(images)}, Attack Success: {linf_success_count}")

    l2_costs = []
    l2_orig_success = []
    l2_success_count = 0

    print("\nRunning L2 BIM attack...")
    for i in range(0, len(images), batch_size):
        batch_images = images[i:i+batch_size].to('cuda')
        batch_labels = labels[i:i+batch_size].to('cuda')

        with torch.no_grad():
            original_preds = model(batch_images).argmax(dim=1)

        _, successes, costs = bim_l2(batch_images, batch_labels, original_pred=original_preds)

        for j in range(len(successes)):
            if successes[j]:
                l2_costs.append(costs[j].item())
                l2_success_count += 1
            else:
                l2_costs.append(500)
            l2_orig_success.append(orig_success_mask[i + j])

        processed = min(i + batch_size, len(images))
        print(f"  Processed {processed}/{len(images)}, Attack Success: {l2_success_count}")

    base_name = os.path.splitext(sample_file)[0]

    linf_output_file = os.path.join(output_dir, f'{base_name}_linf_bim.txt')
    with open(linf_output_file, 'w') as f:
        for cost, orig_suc in zip(linf_costs, linf_orig_success):
            f.write(f"{cost},{orig_suc}\n")
    print(f"Linfinity BIM costs saved to: {linf_output_file}")

    l2_output_file = os.path.join(output_dir, f'{base_name}_l2_bim.txt')
    with open(l2_output_file, 'w') as f:
        for cost, orig_suc in zip(l2_costs, l2_orig_success):
            f.write(f"{cost},{orig_suc}\n")
    print(f"L2 BIM costs saved to: {l2_output_file}")

    print(f"\n=== Linfinity BIM Attack Results ===")
    print(f"Attack Success: {linf_success_count}/{len(images)} ({100*linf_success_count/len(images):.1f}%)")
    valid_costs = [c for c in linf_costs if c < 500]
    if valid_costs:
        print(f"Average attack cost: {np.mean(valid_costs):.2f}")

    print(f"\n=== L2 BIM Attack Results ===")
    print(f"Attack Success: {l2_success_count}/{len(images)} ({100*l2_success_count/len(images):.1f}%)")
    valid_costs = [c for c in l2_costs if c < 500]
    if valid_costs:
        print(f"Average attack cost: {np.mean(valid_costs):.2f}")

print(f"\n{'='*60}")
print("All processing completed!")
print(f"Results saved to: {output_dir}")