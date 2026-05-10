import torch

cost_file = 'D:/aaa_graduate_design/defense/newcifar10/aasd_smoothing_system/adv_samples/test/costs_smooth_grad/autoattack_eps0.1_costs.pth'
data = torch.load(cost_file)
print('Keys:', list(data.keys()))
for k, v in data.items():
    if isinstance(v, torch.Tensor):
        print(f'{k}: shape={v.shape}, dtype={v.dtype}, device={v.device}')
    elif isinstance(v, list):
        print(f'{k}: len={len(v)}, first element type={type(v[0])}')
    else:
        print(f'{k}: type={type(v)}, value={v}')
