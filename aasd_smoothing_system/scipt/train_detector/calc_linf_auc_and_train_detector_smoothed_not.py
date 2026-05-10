import sys
import os
import numpy as np
from sklearn import metrics
from sklearn import neighbors
from scipy import stats
from scipy.special import inv_boxcox
from scipy.stats import normaltest
import pickle


def get_auc(neg_score, pos_score):
    pos_label = np.ones(pos_score.size, dtype=int)
    neg_label = np.zeros(neg_score.size, dtype=int)
    y_score = np.concatenate((pos_score, neg_score))
    y_label = np.concatenate((pos_label, neg_label))
    fpr, tpr, _ = metrics.roc_curve(y_label, y_score)
    auc = 1 - metrics.auc(fpr, tpr)
    return auc


def read_cost_data(path):
    if not os.path.exists(path):
        raise Exception('Data file not exist:', path)
    data = np.loadtxt(path, dtype=int)
    return data


def main():
    cost_train_dir = r'D:\aaa_graduate_design\defense\newcifar10\aasd_smoothing_system\cost_train_smoothed_not'

    benign_path = os.path.join(cost_train_dir, 'clean_samples_linf_bim.txt')
    bim_path = os.path.join(cost_train_dir, 'bim_eps0.1_linf_bim.txt')
    fgsm_path = os.path.join(cost_train_dir, 'fgsm_eps0.1_linf_bim.txt')
    jsma_path = os.path.join(cost_train_dir, 'jsma_eps0.1_linf_bim.txt')
    cw_path = os.path.join(cost_train_dir, 'cw_eps0.1_linf_bim.txt')

    benign_data = read_cost_data(benign_path)
    bim_data = read_cost_data(bim_path)
    fgsm_data = read_cost_data(fgsm_path)
    jsma_data = read_cost_data(jsma_path)
    cw_data = read_cost_data(cw_path)

    print('=' * 50)
    print('L-inf BIM Attack Cost AUC Results (Smoothed Classifier, Standard Gradient)')
    print('=' * 50)

    adv_data_list = [
        ('BIM', bim_data),
        ('FGSM', fgsm_data),
        ('JSMA', jsma_data),
        ('CW', cw_data)
    ]

    auc_results = {}
    for adv_name, adv_data in adv_data_list:
        auc_score = get_auc(benign_data, adv_data)
        auc_results[adv_name] = auc_score
        print(f'L-inf BIM: AUC on {adv_name} examples is: {auc_score:.4f}')

    print()
    print('Training KNN and Z-score detectors...')

    data_train = np.concatenate([benign_data, bim_data, fgsm_data, jsma_data, cw_data])
    data_train = np.expand_dims(data_train, axis=1)

    target_train = np.concatenate([
        np.zeros(len(benign_data)),
        np.ones(len(bim_data)),
        np.ones(len(fgsm_data)),
        np.ones(len(jsma_data)),
        np.ones(len(cw_data))
    ])

    N = 100
    knn_model = neighbors.KNeighborsClassifier(n_neighbors=N)
    knn_model.fit(data_train, target_train)
    train_acc = knn_model.score(data_train, target_train)
    print(f'KNN detector training accuracy: {train_acc:.4f}')

    benign_only = benign_data.copy()
    benign_only[benign_only == 0] = 0.01
    _, p_value = normaltest(benign_only)
    z_score_thrs = 1.281552
    arr_mean = np.mean(benign_only)
    arr_std = np.std(benign_only)

    if p_value < 0.05:
        print('Raw attack cost distribution does not pass normal test, applying Box-Cox transformation')
        _, lmd = stats.boxcox(benign_only)
        thrs_min = arr_mean - z_score_thrs * arr_std
        zscore_thrs_transformed = inv_boxcox(thrs_min, lmd)
    else:
        print('Raw attack cost distribution passes normal test')
        zscore_thrs_transformed = arr_mean - z_score_thrs * arr_std

    zscore_params = {
        'thrs_min': zscore_thrs_transformed,
        'arr_mean': arr_mean,
        'arr_std': arr_std,
        'p_value': p_value,
        'lmd': lmd if p_value < 0.05 else None,
        'z_score_thrs': z_score_thrs
    }

    save_dir = r'D:\aaa_graduate_design\defense\newcifar10\aasd_smoothing_system\detectors_linf_smoothed_not'
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    knn_save_path = os.path.join(save_dir, 'knn_detector_linf_smoothed_not.pkl')
    with open(knn_save_path, 'wb') as f:
        pickle.dump(knn_model, f)
    print(f'KNN detector saved to: {knn_save_path}')

    zscore_save_path = os.path.join(save_dir, 'zscore_detector_linf_smoothed_not.pkl')
    with open(zscore_save_path, 'wb') as f:
        pickle.dump(zscore_params, f)
    print(f'Z-score detector saved to: {zscore_save_path}')

    print()
    print('=' * 50)
    print('Detector Test Results on L-inf BIM Attack Costs (Smoothed, Standard Gradient)')
    print('=' * 50)

    test_data_list = [
        ('benign', benign_data, False),
        ('BIM', bim_data, True),
        ('FGSM', fgsm_data, True),
        ('JSMA', jsma_data, True),
        ('CW', cw_data, True)
    ]

    print('\nKNN Detector Results:')
    for name, data, is_adv in test_data_list:
        data_expanded = np.expand_dims(data, axis=1)
        result = knn_model.predict(data_expanded)
        acc = sum(result) / len(result)
        if is_adv:
            print(f'  {name}: Detection Accuracy = {acc:.4f}')
        else:
            print(f'  {name}: False Positive Rate = {acc:.4f}')

    print('\nZ-score Detector Results:')
    for name, data, is_adv in test_data_list:
        result = [1 if x < zscore_thrs_transformed else 0 for x in data]
        acc = sum(result) / len(result)
        if is_adv:
            print(f'  {name}: Detection Accuracy = {acc:.4f}')
        else:
            print(f'  {name}: False Positive Rate = {acc:.4f}')

    print()
    print('All results saved successfully!')


if __name__ == '__main__':
    main()
