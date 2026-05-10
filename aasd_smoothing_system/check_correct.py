import torch

cost_file = 'D:/aaa_graduate_design/defense/newcifar10/aasd_smoothing_system/adv_samples/test/costs_smooth_grad/autoattack_eps0.1_costs.pth'
data = torch.load(cost_file)
print('smooth_correct 类型:', type(data['smooth_correct']))
print('smooth_correct 长度:', len(data['smooth_correct']))
print('第一个元素类型:', type(data['smooth_correct'][0]))
if hasattr(data['smooth_correct'][0], 'device'):
    print('第一个元素设备:', data['smooth_correct'][0].device)
print('前5个值:', data['smooth_correct'][:5])
