import torch
import torch.nn as nn
from attacks.bim_attacks import LinfinityBIMAttack, L2BIMAttack, LinfinityBIMAttackWithEarlyStop, L2BIMAttackWithEarlyStop

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28*28, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
).to('cuda')

try:
    model.load_state_dict(torch.load('models/base_model.pth', map_location='cuda'))
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Using random initialized model...")

data = torch.load('detector_samples/clean_samples.pth')
clean_images = data['clean_images']
labels = data['labels']

print(f"Total clean samples: {len(clean_images)}")

linf_attack = LinfinityBIMAttack(model, eps=0.1, stepsize=0.01, max_iter=100, device='cuda')
l2_attack = L2BIMAttack(model, eps=0.3, stepsize=0.01, max_iter=100, device='cuda')

print("\nCalculating attack costs...")

linf_costs = []
l2_costs = []

for i in range(len(clean_images)):
    image = clean_images[i].unsqueeze(0).to('cuda')
    label = torch.tensor([labels[i]]).to('cuda')

    _, success, cost = linf_attack(image, label)
    if success:
        linf_costs.append(cost)

    _, success, cost = l2_attack(image, label)
    if success:
        l2_costs.append(cost)

print(f"\nTotal Linfinity BIM success: {len(linf_costs)}")
print("Linfinity BIM attack costs:")
for i in range(0, len(linf_costs), 20):
    print(' '.join(map(str, linf_costs[i:i+20])))

print(f"\nTotal L2 BIM success: {len(l2_costs)}")
print("L2 BIM attack costs:")
for i in range(0, len(l2_costs), 20):
    print(' '.join(map(str, l2_costs[i:i+20])))

print(f"\n=== Summary ===")
print(f"Linfinity BIM - Avg: {sum(linf_costs)/len(linf_costs):.2f}, Min: {min(linf_costs)}, Max: {max(linf_costs)}")
print(f"L2 BIM - Avg: {sum(l2_costs)/len(l2_costs):.2f}, Min: {min(l2_costs)}, Max: {max(l2_costs)}")
