
import torch
import torch.nn as nn
import numpy as np
import os
import pickle
from attacks.bim import FoolboxBIMAttack
from scipy.stats import norm
from statsmodels.stats.proportion import proportion_confint
from math import ceil
from torchvision.models import resnet18

class Smooth(object):
    ABSTAIN = -1

    def __init__(self, base_classifier: torch.nn.Module, num_classes: int, sigma: float):
        self.base_classifier = base_classifier
        self.num_classes = num_classes
        self.sigma = sigma

    def certify(self, x: torch.tensor, n0: int, n: int, alpha: float, batch_size: int) -> tuple:
        self.base_classifier.eval()
        counts_selection = self._sample_noise(x, n0, batch_size)
        cAHat = counts_selection.argmax().item()
        counts_estimation = self._sample_noise(x, n, batch_size)
        nA = counts_estimation[cAHat].item()
        pABar = self._lower_confidence_bound(nA, n, alpha)
        if pABar < 0.5:
            return Smooth.ABSTAIN, 0.0
        else:
            radius = self.sigma * norm.ppf(pABar)
            return cAHat, radius

    def predict(self, x: torch.tensor, n: int, alpha: float, batch_size: int) -> int:
        self.base_classifier.eval()
        counts = self._sample_noise(x, n, batch_size)
        return counts.argmax().item()

    def _sample_noise(self, x: torch.tensor, num: int, batch_size) -> np.ndarray:
        with torch.no_grad():
            counts = np.zeros(self.num_classes, dtype=int)
            for _ in range(ceil(num / batch_size)):
                this_batch_size = min(batch_size, num)
                num -= this_batch_size
                batch = x.repeat((this_batch_size, 1, 1, 1))
                noise = torch.randn_like(batch, device='cuda') * self.sigma
                predictions = self.base_classifier(batch + noise).argmax(1)
                counts += self._count_arr(predictions.cpu().numpy(), self.num_classes)
            return counts

    def _count_arr(self, arr: np.ndarray, length: int) -> np.ndarray:
        counts = np.zeros(length, dtype=int)
        for idx in arr:
            counts[idx] += 1
        return counts

    def _lower_confidence_bound(self, NA: int, N: int, alpha: float) -> float:
        return proportion_confint(NA, N, alpha=2 * alpha, method="beta")[0]

def get_resnet18_mnist():
    """获取适用于MNIST的ResNet-18模型"""
    model = resnet18(pretrained=False)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 10)
    return model

def load_detectors(use_smooth_grad=True):
    detectors = {}
    base_dir = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system'
    
    if use_smooth_grad:
        l2_detector_dir = os.path.join(base_dir, 'detectors_l2_smoothed')
        linf_detector_dir = os.path.join(base_dir, 'detectors_linf_smoothed')
    else:
        l2_detector_dir = os.path.join(base_dir, 'detectors_l2_smoothed_not')
        linf_detector_dir = os.path.join(base_dir, 'detectors_linf_smoothed_not')

    l2_knn_path = os.path.join(l2_detector_dir, 'knn_detector_l2_smoothed.pkl' if use_smooth_grad else 'knn_detector_l2_smoothed_not.pkl')
    with open(l2_knn_path, 'rb') as f:
        detectors['knn_l2'] = pickle.load(f)

    l2_zscore_path = os.path.join(l2_detector_dir, 'zscore_detector_l2_smoothed.pkl' if use_smooth_grad else 'zscore_detector_l2_smoothed_not.pkl')
    with open(l2_zscore_path, 'rb') as f:
        detectors['zscore_l2'] = pickle.load(f)

    linf_knn_path = os.path.join(linf_detector_dir, 'knn_detector_linf_smoothed.pkl' if use_smooth_grad else 'knn_detector_linf_smoothed_not.pkl')
    with open(linf_knn_path, 'rb') as f:
        detectors['knn_linf'] = pickle.load(f)

    linf_zscore_path = os.path.join(linf_detector_dir, 'zscore_detector_linf_smoothed.pkl' if use_smooth_grad else 'zscore_detector_linf_smoothed_not.pkl')
    with open(linf_zscore_path, 'rb') as f:
        detectors['zscore_linf'] = pickle.load(f)

    return detectors

def detect_with_knn(cost, knn_model):
    cost_expanded = np.expand_dims([cost], axis=1)
    result = knn_model.predict(cost_expanded)[0]
    return int(result)

def detect_with_zscore(cost, zscore_params):
    thrs_min = zscore_params['thrs_min']
    if zscore_params['p_value'] < 0.05 and zscore_params['lmd'] is not None:
        from scipy.special import boxcox
        if cost == 0:
            cost = 0.01
        cost_transformed = boxcox([cost], zscore_params['lmd'])[0]
        result = 1 if cost_transformed < thrs_min else 0
    else:
        result = 1 if cost < thrs_min else 0
    return result

def load_or_compute_costs(model, smooth_classifier, images, labels, save_dir, sample_name, 
                          use_smooth_grad=True, smooth_n=100, smooth_alpha=0.01):
    """加载已保存的攻击成本，或计算并保存"""
    
    cost_file = os.path.join(save_dir, f'{sample_name}_costs.pth')
    
    if os.path.exists(cost_file):
        print(f'Loading precomputed costs from {cost_file}')
        data = torch.load(cost_file, map_location='cuda')
        return data['l2_costs'], data['linf_costs'], data['smooth_preds'], data['smooth_correct']
    
    print(f'Computing attack costs for {sample_name}...')
    
    bim_linf = FoolboxBIMAttack(
        model,
        norm='linf',
        eps=0.3,
        stepsize=0.0006,
        iterations=500,
        random_start=False,
        return_early=True,
        device='cuda',
        smooth_classifier=smooth_classifier if use_smooth_grad else None,
        use_smooth_grad=use_smooth_grad
    )

    bim_l2 = FoolboxBIMAttack(
        model,
        norm='l2',
        eps=0.1,
        stepsize=0.0002,
        iterations=500,
        random_start=False,
        return_early=True,
        device='cuda',
        smooth_classifier=smooth_classifier if use_smooth_grad else None,
        use_smooth_grad=use_smooth_grad
    )

    l2_costs = []
    linf_costs = []
    smooth_preds = []
    smooth_correct = []
    
    batch_size = 10
    
    for i in range(0, len(images), batch_size):
        batch_images = images[i:i+batch_size].to('cuda')
        batch_labels = labels[i:i+batch_size].to('cuda')
        
        original_smooth_preds = []
        for img in batch_images:
            pred = smooth_classifier.predict(img, n=smooth_n, alpha=smooth_alpha, batch_size=100)
            original_smooth_preds.append(pred)
        original_smooth_preds = torch.tensor(original_smooth_preds, device='cuda')
        
        _, _, l2_batch_costs = bim_l2(batch_images, batch_labels, original_pred=original_smooth_preds)
        _, _, linf_batch_costs = bim_linf(batch_images, batch_labels, original_pred=original_smooth_preds)
        
        l2_costs.extend([c.item() for c in l2_batch_costs])
        linf_costs.extend([c.item() for c in linf_batch_costs])
        smooth_preds.extend(original_smooth_preds.tolist())
        
        for pred, label in zip(original_smooth_preds, batch_labels):
            smooth_correct.append(pred == label.item())
        
        processed = min(i + batch_size, len(images))
        print(f'  Processed: {processed}/{len(images)}')
    
    os.makedirs(save_dir, exist_ok=True)
    torch.save({
        'l2_costs': l2_costs,
        'linf_costs': linf_costs,
        'smooth_preds': smooth_preds,
        'smooth_correct': smooth_correct,
        'images': images,
        'labels': labels,
        'use_smooth_grad': use_smooth_grad
    }, cost_file)
    print(f'Costs saved to {cost_file}')
    
    return l2_costs, linf_costs, smooth_preds, smooth_correct

def main(use_smooth_grad=True):
    model = get_resnet18_mnist().to('cuda')
    model_path = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\models\resnet18_model.pth'
    model.load_state_dict(torch.load(model_path, map_location='cuda'))
    model.eval()

    sigma = 0.25
    num_classes = 10
    smooth_classifier = Smooth(model, num_classes, sigma)

    detectors = load_detectors(use_smooth_grad)
    print(f'Loaded detectors with {"smooth gradient" if use_smooth_grad else "standard gradient"}')

    test_dir = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\adv_samples_all'
    save_dir = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\cost_test_all'
    save_dir = os.path.join(save_dir, 'smooth_grad' if use_smooth_grad else 'standard_grad')
    
    sample_files = [
        'autoattack.pth',
        'bim.pth',
        'clean.pth',
        'deepfool.pth',
        'fgsm.pth',
        'pgd.pth'
    ]

    results = {}
    detected_anomalies = []

    for sample_file in sample_files:
        print(f'\n{"="*70}')
        print(f'Processing {sample_file}')
        print(f'{"="*70}')

        data = torch.load(os.path.join(test_dir, sample_file), map_location='cuda')
        
        if sample_file == 'clean.pth':
            images = data['images'][:1000]
            labels = data['labels'][:1000]
        else:
            images = data['adv_images'][:1000]
            labels = data['true_labels'][:1000]
        
        sample_name = os.path.splitext(sample_file)[0]
        l2_costs, linf_costs, smooth_preds, smooth_correct = load_or_compute_costs(
            model, smooth_classifier, images, labels, save_dir, sample_name, use_smooth_grad
        )

        print(f'Total samples: {len(images)}')

        sample_results = {
            'knn_l2': {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0},
            'zscore_l2': {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0},
            'knn_linf': {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0},
            'zscore_linf': {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}
        }

        for i in range(len(images)):
            l2_cost = l2_costs[i]
            linf_cost = linf_costs[i]
            is_smooth_correct = smooth_correct[i]

            for det_name in ['knn_l2', 'zscore_l2']:
                if det_name == 'knn_l2':
                    is_anomaly = detect_with_knn(l2_cost, detectors['knn_l2'])
                else:
                    is_anomaly = detect_with_zscore(l2_cost, detectors['zscore_l2'])

                if is_anomaly:
                    if not is_smooth_correct:
                        sample_results[det_name]['tp'] += 1
                    else:
                        sample_results[det_name]['fp'] += 1
                else:
                    if is_smooth_correct:
                        sample_results[det_name]['tn'] += 1
                    else:
                        sample_results[det_name]['fn'] += 1

            for det_name in ['knn_linf', 'zscore_linf']:
                if det_name == 'knn_linf':
                    is_anomaly = detect_with_knn(linf_cost, detectors['knn_linf'])
                else:
                    is_anomaly = detect_with_zscore(linf_cost, detectors['zscore_linf'])

                if is_anomaly:
                    detected_anomalies.append({
                        'sample_file': sample_file,
                        'index': i,
                        'image': images[i],
                        'label': labels[i],
                        'smooth_pred': smooth_preds[i],
                        'smooth_correct': is_smooth_correct,
                        'l2_cost': l2_cost,
                        'linf_cost': linf_cost,
                        'detector': det_name
                    })
                    if not is_smooth_correct:
                        sample_results[det_name]['tp'] += 1
                    else:
                        sample_results[det_name]['fp'] += 1
                else:
                    if is_smooth_correct:
                        sample_results[det_name]['tn'] += 1
                    else:
                        sample_results[det_name]['fn'] += 1

        results[sample_file] = sample_results

        print(f'\nResults for {sample_file}:')
        for det_name in sample_results:
            res = sample_results[det_name]
            print(f'\n  {det_name}:')
            print(f'    TP (异常且分类错误): {res["tp"]}')
            print(f'    FP (异常但分类正确): {res["fp"]}')
            print(f'    TN (正常且分类正确): {res["tn"]}')
            print(f'    FN (正常但分类错误): {res["fn"]}')

    print(f'\n{"="*70}')
    print('Final Summary:')
    print(f'{"="*70}')
    summary_lines = []
    for sample_file in results:
        print(f'\n{sample_file}:')
        summary_lines.append(f'{sample_file}:')
        for det_name in results[sample_file]:
            res = results[sample_file][det_name]
            print(f'  {det_name}: TP={res["tp"]}, FP={res["fp"]}, TN={res["tn"]}, FN={res["fn"]}')
            summary_lines.append(f'  {det_name}: TP={res["tp"]}, FP={res["fp"]}, TN={res["tn"]}, FN={res["fn"]}')
    
    # 保存结果到 txt 文件
    results_dir = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\results'
    os.makedirs(results_dir, exist_ok=True)
    grad_type = 'smooth_grad' if use_smooth_grad else 'standard_grad'
    result_file = os.path.join(results_dir, f'smoothed_detectors_{grad_type}.txt')
    
    with open(result_file, 'w') as f:
        f.write('Final Summary:\n')
        f.write('='*70 + '\n')
        f.write('\n'.join(summary_lines))
    print(f'\nResults saved to {result_file}')

    if detected_anomalies:
        anomalies_file = os.path.join(save_dir, 'detected_anomalies.pth')
        torch.save(detected_anomalies, anomalies_file)
        print(f'\nDetected {len(detected_anomalies)} anomalies saved to {anomalies_file}')

if __name__ == '__main__':
    print('='*70)
    print('Testing with Smooth Gradient')
    print('='*70)
    main(use_smooth_grad=True)
    
    print('\n' + '='*70)
    print('Testing with Standard Gradient')
    print('='*70)
    main(use_smooth_grad=False)
