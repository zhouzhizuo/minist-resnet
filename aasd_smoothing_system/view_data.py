
import torch

# 读取平滑梯度模式的异常样本数据
print('='*60)
print('平滑梯度模式 - 检测到的异常样本')
print('='*60)
smooth_data = torch.load('D:/aaa_graduate_design/defense/newcifar10/aasd_smoothing_system/adv_samples/test/costs_smooth_grad/detected_anomalies.pth')
print(f'总异常样本数: {len(smooth_data)}')
if smooth_data:
    print(f'数据结构: {list(smooth_data[0].keys())}')
    print(f'第一个样本示例:')
    for k, v in smooth_data[0].items():
        if hasattr(v, 'shape'):
            print(f'  {k}: shape={v.shape}')
        else:
            print(f'  {k}: {v}')

print()
print('='*60)
print('标准梯度模式 - 检测到的异常样本')
print('='*60)
standard_data = torch.load('D:/aaa_graduate_design/defense/newcifar10/aasd_smoothing_system/adv_samples/test/costs_standard_grad/detected_anomalies.pth')
print(f'总异常样本数: {len(standard_data)}')
if standard_data:
    print(f'数据结构: {list(standard_data[0].keys())}')
    print(f'第一个样本示例:')
    for k, v in standard_data[0].items():
        if hasattr(v, 'shape'):
            print(f'  {k}: shape={v.shape}')
        else:
            print(f'  {k}: {v}')
