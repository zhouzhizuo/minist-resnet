
import torch
import numpy as np

def analyze_data(data, mode_name):
    print(f'\n{"="*70}')
    print(f'{mode_name} - 完整数据分析')
    print(f'{"="*70}')
    
    # 基本统计
    print(f'总异常样本数: {len(data)}')
    
    # 按检测器分类统计
    detector_counts = {}
    file_counts = {}
    l2_costs = []
    linf_costs = []
    
    for item in data:
        detector = item['detector']
        sample_file = item['sample_file']
        
        detector_counts[detector] = detector_counts.get(detector, 0) + 1
        file_counts[sample_file] = file_counts.get(sample_file, 0) + 1
        l2_costs.append(item['l2_cost'])
        linf_costs.append(item['linf_cost'])
    
    # 检测器分布
    print('\n【检测器分布】')
    for det, cnt in sorted(detector_counts.items()):
        print(f'  {det}: {cnt} 个 ({cnt/len(data):.1%})')
    
    # 来源文件分布
    print('\n【来源文件分布】')
    for f, cnt in sorted(file_counts.items()):
        print(f'  {f}: {cnt} 个')
    
    # 攻击成本统计
    print('\n【攻击成本统计】')
    print(f'  L2成本 - 均值: {np.mean(l2_costs):.1f}, 中位数: {np.median(l2_costs):.1f}, 最小: {min(l2_costs)}, 最大: {max(l2_costs)}')
    print(f'  Linf成本 - 均值: {np.mean(linf_costs):.1f}, 中位数: {np.median(linf_costs):.1f}, 最小: {min(linf_costs)}, 最大: {max(linf_costs)}')
    
    # 平滑分类器预测正确性统计
    correct_counts = {'正确': 0, '错误': 0}
    for item in data:
        if item['smooth_correct'].item() == 1:
            correct_counts['正确'] += 1
        else:
            correct_counts['错误'] += 1
    
    print('\n【平滑分类器预测结果】')
    for status, cnt in correct_counts.items():
        print(f'  预测{status}: {cnt} 个 ({cnt/len(data):.1%})')

# 读取数据
smooth_data = torch.load('D:/aaa_graduate_design/defense/newcifar10/aasd_smoothing_system/adv_samples/test/costs_smooth_grad/detected_anomalies.pth')
standard_data = torch.load('D:/aaa_graduate_design/defense/newcifar10/aasd_smoothing_system/adv_samples/test/costs_standard_grad/detected_anomalies.pth')

# 分析
analyze_data(smooth_data, '平滑梯度模式')
analyze_data(standard_data, '标准梯度模式')

# 输出样本详情（前10个）
print('\n' + '='*70)
print('平滑梯度模式 - 前10个异常样本详情')
print('='*70)
for i, item in enumerate(smooth_data[:10]):
    print(f'\n样本 {i+1}:')
    print(f'  文件: {item["sample_file"]}')
    print(f'  索引: {item["index"]}')
    print(f'  真实标签: {item["label"].item()}')
    print(f'  平滑预测: {item["smooth_pred"]}')
    print(f'  预测正确: {"是" if item["smooth_correct"].item() == 1 else "否"}')
    print(f'  L2成本: {item["l2_cost"]}')
    print(f'  Linf成本: {item["linf_cost"]}')
    print(f'  检测检测器: {item["detector"]}')
