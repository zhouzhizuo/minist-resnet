import torch
import pickle
import os
import numpy as np

base_dir = 'D:/aaa_graduate_design/defense/newcifar10/aasd_smoothing_system/adv_samples/test'

def load_all_costs(cost_dir):
    costs = {}
    for f in os.listdir(cost_dir):
        if f.endswith('_costs.pth'):
            data = torch.load(os.path.join(cost_dir, f))
            l2 = data['l2_costs']
            linf = data['linf_costs']
            correct_list = data['smooth_correct']

            if isinstance(l2, torch.Tensor):
                l2 = l2.cpu().numpy()
            if isinstance(linf, torch.Tensor):
                linf = linf.cpu().numpy()

            correct = []
            for c in correct_list:
                if isinstance(c, torch.Tensor):
                    correct.append(c.cpu().item())
                else:
                    correct.append(c)

            costs[f.replace('_costs.pth', '')] = {
                'l2_costs': np.array(l2),
                'linf_costs': np.array(linf),
                'correct': np.array(correct)
            }
    return costs

def load_detectors(linf_dir, l2_dir, suffix=''):
    with open(os.path.join(linf_dir, f'knn_detector_linf{suffix}.pkl'), 'rb') as f:
        knn_linf = pickle.load(f)
    with open(os.path.join(linf_dir, f'zscore_detector_linf{suffix}.pkl'), 'rb') as f:
        zscore_linf = pickle.load(f)
    with open(os.path.join(l2_dir, f'knn_detector_l2{suffix}.pkl'), 'rb') as f:
        knn_l2 = pickle.load(f)
    with open(os.path.join(l2_dir, f'zscore_detector_l2{suffix}.pkl'), 'rb') as f:
        zscore_l2 = pickle.load(f)
    return knn_linf, zscore_linf, knn_l2, zscore_l2

def predict_knn(knn, X):
    if isinstance(X, torch.Tensor):
        X = X.cpu().numpy()
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return knn.predict(X)

def predict_zscore(zscore_detector, X):
    if isinstance(X, torch.Tensor):
        X = X.cpu().numpy()
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    z_scores = (X.flatten() - zscore_detector['arr_mean']) / zscore_detector['arr_std']
    threshold = zscore_detector['z_score_thrs']
    return (z_scores < -threshold).astype(int)

def compute_metrics(costs_dict, knn_linf, zscore_linf, knn_l2, zscore_l2):
    results = {}
    for name, data in costs_dict.items():
        results[name] = {}
        l2_costs = data['l2_costs']
        linf_costs = data['linf_costs']
        correct = data['correct']

        knn_l2_pred = predict_knn(knn_l2, l2_costs)
        zscore_l2_pred = predict_zscore(zscore_l2, l2_costs)
        knn_linf_pred = predict_knn(knn_linf, linf_costs)
        zscore_linf_pred = predict_zscore(zscore_linf, linf_costs)

        for det_name, pred in [('knn_l2', knn_l2_pred), ('zscore_l2', zscore_l2_pred),
                                ('knn_linf', knn_linf_pred), ('zscore_linf', zscore_linf_pred)]:
            pred = np.array(pred)
            TP = int(((pred == 1) & (correct == 0)).sum())
            FP = int(((pred == 1) & (correct == 1)).sum())
            TN = int(((pred == 0) & (correct == 1)).sum())
            FN = int(((pred == 0) & (correct == 0)).sum())
            results[name][det_name] = {'TP': TP, 'FP': FP, 'TN': TN, 'FN': FN}
    return results

def print_results(title, results):
    print(f'\n{title}')
    print('=' * 140)
    print(f'\n{"样本":<15}|{"knn_l2":<35}|{"zscore_l2":<35}|{"knn_linf":<35}|{"zscore_linf":<35}')
    print(f'{"":<15}|{"TP    FP    TN    FN":<35}|{"TP    FP    TN    FN":<35}|{"TP    FP    TN    FN":<35}|{"TP    FP    TN    FN":<35}')
    print('-' * 175)

    for name in ['autoattack_eps0.1', 'bim_eps0.1', 'clean_eps0.1', 'deepfool_eps0.1', 'fgsm_eps0.1', 'pgd_eps0.1']:
        if name in results:
            row = name.replace('_eps0.1', '')
            for det in ['knn_l2', 'zscore_l2', 'knn_linf', 'zscore_linf']:
                r = results[name][det]
                row += f'|{r["TP"]:5}  {r["FP"]:5}  {r["TN"]:5}  {r["FN"]:5} '
            print(row)

# 平滑梯度模式
smooth_costs = load_all_costs(os.path.join(base_dir, 'costs_smooth_grad'))
knn_linf, zscore_linf, knn_l2, zscore_l2 = load_detectors(
    'D:/aaa_graduate_design/defense/newcifar10/aasd_smoothing_system/detectors_linf_smoothed',
    'D:/aaa_graduate_design/defense/newcifar10/aasd_smoothing_system/detectors_l2_smoothed',
    '_smoothed'
)
smooth_results = compute_metrics(smooth_costs, knn_linf, zscore_linf, knn_l2, zscore_l2)
print_results('平滑梯度模式 - 完整测试结果', smooth_results)

# 标准梯度模式
standard_costs = load_all_costs(os.path.join(base_dir, 'costs_standard_grad'))
knn_linf, zscore_linf, knn_l2, zscore_l2 = load_detectors(
    'D:/aaa_graduate_design/defense/newcifar10/aasd_smoothing_system/detectors_linf_smoothed_not',
    'D:/aaa_graduate_design/defense/newcifar10/aasd_smoothing_system/detectors_l2_smoothed_not',
    '_smoothed_not'
)
standard_results = compute_metrics(standard_costs, knn_linf, zscore_linf, knn_l2, zscore_l2)
print_results('标准梯度模式 - 完整测试结果', standard_results)
