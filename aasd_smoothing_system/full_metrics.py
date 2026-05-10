import torch
import numpy as np

# 定义计算函数
def compute_full_metrics():
    # 测试文件列表
    test_files = ['autoattack_eps0.1.pth', 'bim_eps0.1.pth', 'clean_eps0.1.pth',
                  'deepfool_eps0.1.pth', 'fgsm_eps0.1.pth', 'pgd_eps0.1.pth']

    # 检测器列表
    detectors = ['knn_l2', 'zscore_l2', 'knn_linf', 'zscore_linf']

    # 加载异常样本数据
    smooth_anomalies = torch.load('D:/aaa_graduate_design/defense/newcifar10/aasd_smoothing_system/adv_samples/test/costs_smooth_grad/detected_anomalies.pth')
    standard_anomalies = torch.load('D:/aaa_graduate_design/defense/newcifar10/aasd_smoothing_system/adv_samples/test/costs_standard_grad/detected_anomalies.pth')

    def build_detection_dict(anomalies):
        result = {}
        for det in detectors:
            result[det] = {}
            for f in test_files:
                result[det][f] = {'TP': 0, 'FP': 0, 'TN': 0, 'FN': 0}
        for item in anomalies:
            det = item['detector']
            f = item['sample_file']
            is_attack = f != 'clean_eps0.1.pth'
            correct = item['smooth_correct'].item() == 1
            if det in result and f in result[det]:
                if is_attack and not correct:
                    result[det][f]['TP'] += 1
                elif is_attack and correct:
                    result[det][f]['FP'] += 1
                elif not is_attack and correct:
                    result[det][f]['TN'] += 1
                elif not is_attack and not correct:
                    result[det][f]['FN'] += 1
        return result

    def print_results(name, data):
        print(f'\n{"="*100}')
        print(f'{name}')
        print(f'{"="*100}')
        print(f'{"样本":<20} {"knn_l2":<25} {"zscore_l2":<25} {"knn_linf":<25} {"zscore_linf":<25}')
        print(f'{"":<20} {"TP FP TN FN":<25} {"TP FP TN FN":<25} {"TP FP TN FN":<25} {"TP FP TN FN":<25}')
        print('-'*100)
        for f in test_files:
            row = f.replace('_eps0.1.pth', '')
            for det in detectors:
                vals = data[det][f]
                row += f' {vals["TP"]:3} {vals["FP"]:3} {vals["TN"]:3} {vals["FN"]:3}  '
            print(row)

    smooth_data = build_detection_dict(smooth_anomalies)
    standard_data = build_detection_dict(standard_anomalies)

    print_results('平滑梯度模式', smooth_data)
    print_results('标准梯度模式', standard_data)

    # 计算总计
    print(f'\n{"="*100}')
    print('总计（所有攻击样本）')
    print(f'{"="*100}')

    for name, data in [('平滑梯度', smooth_data), ('标准梯度', standard_data)]:
        print(f'\n{name}模式:')
        totals = {det: {'TP': 0, 'FP': 0, 'TN': 0, 'FN': 0} for det in detectors}
        attack_files = ['autoattack_eps0.1.pth', 'bim_eps0.1.pth', 'deepfool_eps0.1.pth', 'fgsm_eps0.1.pth', 'pgd_eps0.1.pth']
        clean_file = 'clean_eps0.1.pth'

        for det in detectors:
            for f in attack_files:
                totals[det]['TP'] += data[det][f]['TP']
                totals[det]['FP'] += data[det][f]['FP']
            totals[det]['TN'] = data[det][clean_file]['TN']
            totals[det]['FN'] = data[det][clean_file]['FN']

        print(f'{"检测器":<15} {"TP":<8} {"FP":<8} {"TN":<8} {"FN":<8} {"TPR":<8} {"FPR":<8}')
        print('-'*60)
        for det in detectors:
            t = totals[det]
            tpr = t['TP'] / (t['TP'] + t['FN']) if (t['TP'] + t['FN']) > 0 else 0
            fpr = t['FP'] / (t['FP'] + t['TN']) if (t['FP'] + t['TN']) > 0 else 0
            print(f'{det:<15} {t["TP"]:<8} {t["FP"]:<8} {t["TN"]:<8} {t["FN"]:<8} {tpr:<8.3f} {fpr:<8.3f}')

compute_full_metrics()
