import torch

# 检查costs文件结构
cost_file = 'D:/aaa_graduate_design/defense/newcifar10/aasd_smoothing_system/adv_samples/test/costs_smooth_grad/autoattack_eps0.1_costs.pth'
data = torch.load(cost_file)
print('costs文件结构:')
print(f'类型: {type(data)}')
if isinstance(data, dict):
    print(f'键: {list(data.keys())}')
    for k, v in data.items():
        if hasattr(v, 'shape'):
            print(f'  {k}: shape={v.shape}')
        elif isinstance(v, list):
            print(f'  {k}: list of len {len(v)}')
        else:
            print(f'  {k}: {v}')
elif isinstance(data, list):
    print(f'列表长度: {len(data)}')
    if len(data) > 0:
        print(f'第一个元素类型: {type(data[0])}')
        if isinstance(data[0], dict):
            print(f'第一个元素键: {list(data[0].keys())}')
