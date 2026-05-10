
import torch
import torch.nn as nn
import numpy as np
import os
import pickle
from attacks.bim import FoolboxBIMAttack
from torchvision.models import resnet18

def get_resnet18_mnist():
    """获取适用于MNIST的ResNet-18模型"""
    model = resnet18(pretrained=False)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 10)
    return model

def load_detectors():
    detectors = {}

    l2_knn_path = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\detectors_l2\knn_detector_l2.pkl'
    with open(l2_knn_path, 'rb') as f:
        detectors['knn_l2'] = pickle.load(f)

    l2_zscore_path = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\detectors_l2\zscore_detector_l2.pkl'
    with open(l2_zscore_path, 'rb') as f:
        detectors['zscore_l2'] = pickle.load(f)

    linf_knn_path = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\detectors_linf\knn_detector_linf.pkl'
    with open(linf_knn_path, 'rb') as f:
        detectors['knn_linf'] = pickle.load(f)

    linf_zscore_path = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\detectors_linf\zscore_detector_linf.pkl'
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

def main():
    model = get_resnet18_mnist().to('cuda')
    model_path = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\models\resnet18_model.pth'
    model.load_state_dict(torch.load(model_path, map_location='cuda'))
    model.eval()

    detectors = load_detectors()

    bim_linf = FoolboxBIMAttack(
        model,
        norm='linf',
        eps=0.3,
        stepsize=0.0006,
        iterations=500,
        random_start=False,
        return_early=True,
        device='cuda'
    )

    bim_l2 = FoolboxBIMAttack(
        model,
        norm='l2',
        eps=0.1,
        stepsize=0.0002,
        iterations=500,
        random_start=False,
        return_early=True,
        device='cuda'
    )

    test_dir = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\adv_samples_all'
    cost_test_dir = r'D:\aaa_graduate_design\defense\new_resnet_minist\aasd_smoothing_system\cost_test_all'

    if not os.path.exists(cost_test_dir):
        os.makedirs(cost_test_dir)

    sample_files = [
        'autoattack.pth',
        'bim.pth',
        'clean.pth',
        'deepfool.pth',
        'fgsm.pth',
        'pgd.pth'
    ]

    results = {}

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

        print(f'Total samples: {len(images)}')

        sample_results = {
            'knn_l2': {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0},
            'zscore_l2': {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0},
            'knn_linf': {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0},
            'zscore_linf': {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}
        }

        l2_costs_list = []
        linf_costs_list = []

        batch_size = 10

        for i in range(0, len(images), batch_size):
            batch_images = images[i:i+batch_size].to('cuda')
            batch_labels = labels[i:i+batch_size].to('cuda')

            with torch.no_grad():
                base_preds = model(batch_images).argmax(dim=1)

            _, _, l2_costs = bim_l2(batch_images, batch_labels, original_pred=base_preds)
            _, _, linf_costs = bim_linf(batch_images, batch_labels, original_pred=base_preds)

            for j in range(len(batch_images)):
                l2_costs_list.append(l2_costs[j].item())
                linf_costs_list.append(linf_costs[j].item())

                img = batch_images[j]
                label = batch_labels[j]
                l2_cost = l2_costs[j].item()
                linf_cost = linf_costs[j].item()

                with torch.no_grad():
                    base_pred = model(img.unsqueeze(0)).argmax(dim=1)[0]
                base_correct = (base_pred == label.item())

                for det_name in ['knn_l2', 'zscore_l2']:
                    if det_name == 'knn_l2':
                        is_anomaly = detect_with_knn(l2_cost, detectors['knn_l2'])
                    else:
                        is_anomaly = detect_with_zscore(l2_cost, detectors['zscore_l2'])

                    if is_anomaly:
                        if not base_correct:
                            sample_results[det_name]['tp'] += 1
                        else:
                            sample_results[det_name]['fp'] += 1
                    else:
                        if base_correct:
                            sample_results[det_name]['tn'] += 1
                        else:
                            sample_results[det_name]['fn'] += 1

                for det_name in ['knn_linf', 'zscore_linf']:
                    if det_name == 'knn_linf':
                        is_anomaly = detect_with_knn(linf_cost, detectors['knn_linf'])
                    else:
                        is_anomaly = detect_with_zscore(linf_cost, detectors['zscore_linf'])

                    if is_anomaly:
                        if not base_correct:
                            sample_results[det_name]['tp'] += 1
                        else:
                            sample_results[det_name]['fp'] += 1
                    else:
                        if base_correct:
                            sample_results[det_name]['tn'] += 1
                        else:
                            sample_results[det_name]['fn'] += 1

            processed = min(i + batch_size, len(images))
            print(f'Processed: {processed}/{len(images)}')

        results[sample_file] = sample_results

        sample_prefix = sample_file.replace('.pth', '')
        l2_cost_path = os.path.join(cost_test_dir, f'{sample_prefix}_l2_bim.txt')
        linf_cost_path = os.path.join(cost_test_dir, f'{sample_prefix}_linf_bim.txt')

        np.savetxt(l2_cost_path, np.array(l2_costs_list), fmt='%d')
        np.savetxt(linf_cost_path, np.array(l2_costs_list), fmt='%d')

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
    result_file = os.path.join(results_dir, 'base_detectors.txt')
    
    with open(result_file, 'w') as f:
        f.write('Final Summary:\n')
        f.write('='*70 + '\n')
        f.write('\n'.join(summary_lines))
    print(f'\nResults saved to {result_file}')

if __name__ == '__main__':
    main()
