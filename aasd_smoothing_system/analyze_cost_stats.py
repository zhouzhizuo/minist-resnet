
import numpy as np
import os

def load_cost_data(path):
    if not os.path.exists(path):
        raise Exception('Data file not exist: ' + path)
    return np.loadtxt(path, dtype=int)

def analyze_cost_distribution(cost_data, name):
    print('\n' + '=' * 50)
    print('Analysis for ' + name)
    print('=' * 50)
    print('Total samples: ' + str(len(cost_data)))
    print('Mean: ' + str(round(np.mean(cost_data), 2)))
    print('Std: ' + str(round(np.std(cost_data), 2)))
    print('Median: ' + str(round(np.median(cost_data), 2)))
    print('Min: ' + str(np.min(cost_data)) + ', Max: ' + str(np.max(cost_data)))
    
    thresholds = [50, 100, 150, 200, 250, 300]
    for threshold in thresholds:
        count = np.sum(cost_data &lt; threshold)
        pct = round(count / len(cost_data) * 100, 1)
        print('Samples &lt; ' + str(threshold) + ': ' + str(count) + ' (' + str(pct) + '%)')
    
    return cost_data

def calculate_overlap(data1, data2):
    min_val = min(np.min(data1), np.min(data2))
    max_val = max(np.max(data1), np.max(data2))
    bins = np.linspace(min_val, max_val, 100)
    
    hist1, _ = np.histogram(data1, bins=bins, density=True)
    hist2, _ = np.histogram(data2, bins=bins, density=True)
    
    overlap = np.sum(np.minimum(hist1, hist2)) * (bins[1] - bins[0])
    return overlap

def calculate_separability(clean_data, adv_data):
    clean_mean = np.mean(clean_data)
    adv_mean = np.mean(adv_data)
    clean_std = np.std(clean_data)
    adv_std = np.std(adv_data)
    
    pooled_std = np.sqrt((clean_std**2 + adv_std**2) / 2)
    cohens_d = abs(clean_mean - adv_mean) / pooled_std
    
    overlap = calculate_overlap(clean_data, adv_data)
    
    return {
        'clean_mean': clean_mean,
        'adv_mean': adv_mean,
        'clean_std': clean_std,
        'adv_std': adv_std,
        'cohens_d': cohens_d,
        'overlap': overlap
    }

def main():
    cost_train_dir = r'D:\aaa_graduate_design\defense\+\aasd_smoothing_system\cost_train'
    cost_test_dir = r'D:\aaa_graduate_design\defense\+\aasd_smoothing_system\cost_test'
    
    print('=' * 80)
    print('基分类器 - 训练样本攻击成本分析 (L∞)')
    print('=' * 80)
    
    train_linf = {
        'Clean': load_cost_data(os.path.join(cost_train_dir, 'clean_samples_linf_bim.txt')),
        'BIM': load_cost_data(os.path.join(cost_train_dir, 'bim_eps0.3_linf_bim.txt')),
        'FGSM': load_cost_data(os.path.join(cost_train_dir, 'fgsm_eps0.3_linf_bim.txt')),
        'JSMA': load_cost_data(os.path.join(cost_train_dir, 'jsma_eps0.3_linf_bim.txt')),
        'CW': load_cost_data(os.path.join(cost_train_dir, 'cw_eps0.3_linf_bim.txt'))
    }
    
    for name, data in train_linf.items():
        analyze_cost_distribution(data, 'Train - ' + name + ' (L∞)')
    
    print('\n' + '=' * 80)
    print('基分类器 - 测试样本攻击成本分析 (L∞)')
    print('=' * 80)
    
    test_linf = {
        'Clean': load_cost_data(os.path.join(cost_test_dir, 'clean_eps0.1_linf_bim.txt')),
        'AutoAttack': load_cost_data(os.path.join(cost_test_dir, 'autoattack_eps0.1_linf_bim.txt')),
        'BIM': load_cost_data(os.path.join(cost_test_dir, 'bim_eps0.1_linf_bim.txt')),
        'DeepFool': load_cost_data(os.path.join(cost_test_dir, 'deepfool_eps0.1_linf_bim.txt')),
        'FGSM': load_cost_data(os.path.join(cost_test_dir, 'fgsm_eps0.1_linf_bim.txt')),
        'PGD': load_cost_data(os.path.join(cost_test_dir, 'pgd_eps0.1_linf_bim.txt'))
    }
    
    for name, data in test_linf.items():
        analyze_cost_distribution(data, 'Test - ' + name + ' (L∞)')
    
    print('\n' + '=' * 80)
    print('可分离性分析')
    print('=' * 80)
    
    print('\nL∞ 范数 - 测试集可分离性:')
    for name in ['AutoAttack', 'BIM', 'DeepFool', 'FGSM', 'PGD']:
        sep = calculate_separability(test_linf['Clean'], test_linf[name])
        print('\n  ' + name + ':')
        print('    Clean mean: ' + str(round(sep['clean_mean'], 2)) + ', Adv mean: ' + str(round(sep['adv_mean'], 2)))
        print('    Cohen\'s d: ' + str(round(sep['cohens_d'], 2)) + ', Overlap: ' + str(round(sep['overlap'], 4)))
    
    print('\n' + '=' * 80)
    print('检测器性能深度分析')
    print('=' * 80)
    
    print('\n【1. zscore_linf 为什么表现异常？】')
    print('   - 几乎所有样本都被标记为异常 (TN=0)')
    print('   - 原因分析:')
    print('     a) 训练和测试的攻击成本分布差异巨大')
    print('     b) 训练时Clean样本L∞成本均值: ' + str(round(np.mean(train_linf['Clean']), 2)))
    print('     c) 测试时Clean样本L∞成本均值: ' + str(round(np.mean(test_linf['Clean']), 2)))
    print('     d) Z-score基于训练数据的统计阈值，对分布偏移敏感')
    
    print('\n【2. AutoAttack 为什么检测效果最好？】')
    aa_sep = calculate_separability(test_linf['Clean'], test_linf['AutoAttack'])
    print('   - Clean均值: ' + str(round(aa_sep['clean_mean'], 2)) + ', AutoAttack均值: ' + str(round(aa_sep['adv_mean'], 2)))
    print('   - 分布重叠: ' + str(round(aa_sep['overlap'], 4)))
    print('   - 原因: AutoAttack生成的样本攻击成本与干净样本差异最大')
    
    print('\n【3. DeepFool 为什么检测效果最差？】')
    df_sep = calculate_separability(test_linf['Clean'], test_linf['DeepFool'])
    print('   - Clean均值: ' + str(round(df_sep['clean_mean'], 2)) + ', DeepFool均值: ' + str(round(df_sep['adv_mean'], 2)))
    print('   - 分布重叠: ' + str(round(df_sep['overlap'], 4)))
    print('   - 原因: DeepFool生成的样本攻击成本与干净样本高度重叠')
    
    print('\n【4. KNN 为什么比 Z-score 鲁棒？】')
    print('   - KNN: 基于邻居投票，对分布偏移有一定容忍度')
    print('   - Z-score: 基于固定统计阈值，对分布偏移敏感')
    print('   - 结果: KNN在分布变化时表现更稳定')
    
    print('\n【5. 为什么不同攻击类型的检测效果差异大？】')
    print('   - 每种攻击类型的优化目标不同，导致攻击成本分布不同')
    print('   - FGSM: 单步攻击，通常攻击成本低')
    print('   - BIM/PGD: 迭代攻击，攻击成本中等')
    print('   - DeepFool: 寻找最小扰动，攻击成本高(接近干净样本)')
    print('   - AutoAttack: 综合多种攻击，攻击成本低')
    
    print('\n【6. 训练-测试不匹配问题】')
    print('   - 训练: eps=0.3, 测试: eps=0.1')
    print('   - 训练样本: ' + str(len(train_linf['Clean'])) + '干净 + ' + str(len(train_linf['BIM'])) + '各攻击')
    print('   - 测试样本: 1000个')
    print('   - 影响: eps减小导致攻击成本分布整体右移(攻击更难)')

if __name__ == '__main__':
    main()

