
import numpy as np
import os
import matplotlib.pyplot as plt
from scipy import stats

def load_cost_data(path):
    if not os.path.exists(path):
        raise Exception(f'Data file not exist: {path}')
    return np.loadtxt(path, dtype=int)

def analyze_cost_distribution(cost_data, name):
    print(f'\n{"="*50}')
    print(f'Analysis for {name}')
    print(f'{"="*50}')
    print(f'Total samples: {len(cost_data)}')
    print(f'Mean: {np.mean(cost_data):.2f}')
    print(f'Std: {np.std(cost_data):.2f}')
    print(f'Median: {np.median(cost_data):.2f}')
    print(f'Min: {np.min(cost_data)}, Max: {np.max(cost_data)}')
    print(f'Percentiles (25/50/75): {np.percentile(cost_data, 25)}, {np.percentile(cost_data, 50)}, {np.percentile(cost_data, 75)}')
    return cost_data

def plot_cost_distributions(cost_dict, title, save_path=None):
    plt.figure(figsize=(15, 10))
    
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    
    for i, (name, data) in enumerate(cost_dict.items()):
        plt.subplot(2, 3, i+1)
        plt.hist(data, bins=50, alpha=0.7, color=colors[i%len(colors)], edgecolor='black')
        plt.title(f'{name} (n={len(data)})')
        plt.xlabel('Attack Cost (iterations)')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Plot saved to: {save_path}')
    plt.show()

def plot_comparison(clean_data, adv_data_dict, title, save_path=None):
    plt.figure(figsize=(16, 8))
    
    all_data = [clean_data] + list(adv_data_dict.values())
    all_names = ['Clean'] + list(adv_data_dict.keys())
    
    bp = plt.boxplot(all_data, labels=all_names, patch_artist=True)
    
    colors = ['lightblue', 'lightcoral', 'lightgreen', 'orange', 'plum']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    
    plt.title(title, fontsize=14)
    plt.ylabel('Attack Cost (iterations)')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Plot saved to: {save_path}')
    plt.show()

def main():
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    cost_train_dir = r'D:\aaa_graduate_design\defense\+\aasd_smoothing_system\cost_train'
    cost_test_dir = r'D:\aaa_graduate_design\defense\+\aasd_smoothing_system\cost_test'
    
    print('='*80)
    print('基分类器 - 训练样本攻击成本分析 (L∞)')
    print('='*80)
    
    train_linf = {
        'Clean': load_cost_data(os.path.join(cost_train_dir, 'clean_samples_linf_bim.txt')),
        'BIM': load_cost_data(os.path.join(cost_train_dir, 'bim_eps0.3_linf_bim.txt')),
        'FGSM': load_cost_data(os.path.join(cost_train_dir, 'fgsm_eps0.3_linf_bim.txt')),
        'JSMA': load_cost_data(os.path.join(cost_train_dir, 'jsma_eps0.3_linf_bim.txt')),
        'CW': load_cost_data(os.path.join(cost_train_dir, 'cw_eps0.3_linf_bim.txt'))
    }
    
    for name, data in train_linf.items():
        analyze_cost_distribution(data, f'Train - {name} (L∞)')
    
    plot_cost_distributions(train_linf, '基分类器 - 训练样本攻击成本分布 (L∞)', 'train_linf_dist.png')
    plot_comparison(train_linf['Clean'], {k: v for k, v in train_linf.items() if k != 'Clean'}, 
                   '基分类器 - 训练样本攻击成本箱线图 (L∞)', 'train_linf_boxplot.png')
    
    print('\n' + '='*80)
    print('基分类器 - 训练样本攻击成本分析 (L2)')
    print('='*80)
    
    train_l2 = {
        'Clean': load_cost_data(os.path.join(cost_train_dir, 'clean_samples_l2_bim.txt')),
        'BIM': load_cost_data(os.path.join(cost_train_dir, 'bim_eps0.3_l2_bim.txt')),
        'FGSM': load_cost_data(os.path.join(cost_train_dir, 'fgsm_eps0.3_l2_bim.txt')),
        'JSMA': load_cost_data(os.path.join(cost_train_dir, 'jsma_eps0.3_l2_bim.txt')),
        'CW': load_cost_data(os.path.join(cost_train_dir, 'cw_eps0.3_l2_bim.txt'))
    }
    
    for name, data in train_l2.items():
        analyze_cost_distribution(data, f'Train - {name} (L2)')
    
    plot_cost_distributions(train_l2, '基分类器 - 训练样本攻击成本分布 (L2)', 'train_l2_dist.png')
    plot_comparison(train_l2['Clean'], {k: v for k, v in train_l2.items() if k != 'Clean'}, 
                   '基分类器 - 训练样本攻击成本箱线图 (L2)', 'train_l2_boxplot.png')
    
    print('\n' + '='*80)
    print('基分类器 - 测试样本攻击成本分析 (L∞)')
    print('='*80)
    
    test_linf = {
        'Clean': load_cost_data(os.path.join(cost_test_dir, 'clean_eps0.1_linf_bim.txt')),
        'AutoAttack': load_cost_data(os.path.join(cost_test_dir, 'autoattack_eps0.1_linf_bim.txt')),
        'BIM': load_cost_data(os.path.join(cost_test_dir, 'bim_eps0.1_linf_bim.txt')),
        'DeepFool': load_cost_data(os.path.join(cost_test_dir, 'deepfool_eps0.1_linf_bim.txt')),
        'FGSM': load_cost_data(os.path.join(cost_test_dir, 'fgsm_eps0.1_linf_bim.txt')),
        'PGD': load_cost_data(os.path.join(cost_test_dir, 'pgd_eps0.1_linf_bim.txt'))
    }
    
    for name, data in test_linf.items():
        analyze_cost_distribution(data, f'Test - {name} (L∞)')
    
    plot_comparison(test_linf['Clean'], {k: v for k, v in test_linf.items() if k != 'Clean'}, 
                   '基分类器 - 测试样本攻击成本箱线图 (L∞)', 'test_linf_boxplot.png')
    
    print('\n' + '='*80)
    print('基分类器 - 测试样本攻击成本分析 (L2)')
    print('='*80)
    
    test_l2 = {
        'Clean': load_cost_data(os.path.join(cost_test_dir, 'clean_eps0.1_l2_bim.txt')),
        'AutoAttack': load_cost_data(os.path.join(cost_test_dir, 'autoattack_eps0.1_l2_bim.txt')),
        'BIM': load_cost_data(os.path.join(cost_test_dir, 'bim_eps0.1_l2_bim.txt')),
        'DeepFool': load_cost_data(os.path.join(cost_test_dir, 'deepfool_eps0.1_l2_bim.txt')),
        'FGSM': load_cost_data(os.path.join(cost_test_dir, 'fgsm_eps0.1_l2_bim.txt')),
        'PGD': load_cost_data(os.path.join(cost_test_dir, 'pgd_eps0.1_l2_bim.txt'))
    }
    
    for name, data in test_l2.items():
        analyze_cost_distribution(data, f'Test - {name} (L2)')
    
    plot_comparison(test_l2['Clean'], {k: v for k, v in test_l2.items() if k != 'Clean'}, 
                   '基分类器 - 测试样本攻击成本箱线图 (L2)', 'test_l2_boxplot.png')
    
    print('\n' + '='*80)
    print('分布重叠分析')
    print('='*80)
    
    def calculate_overlap(data1, data2):
        min_val = min(np.min(data1), np.min(data2))
        max_val = max(np.max(data1), np.max(data2))
        bins = np.linspace(min_val, max_val, 100)
        
        hist1, _ = np.histogram(data1, bins=bins, density=True)
        hist2, _ = np.histogram(data2, bins=bins, density=True)
        
        overlap = np.sum(np.minimum(hist1, hist2)) * (bins[1] - bins[0])
        return overlap
    
    print('\nL∞ 范数 - 与干净样本的重叠:')
    for name in ['AutoAttack', 'BIM', 'DeepFool', 'FGSM', 'PGD']:
        overlap = calculate_overlap(test_linf['Clean'], test_linf[name])
        print(f'  {name}: {overlap:.4f}')
    
    print('\nL2 范数 - 与干净样本的重叠:')
    for name in ['AutoAttack', 'BIM', 'DeepFool', 'FGSM', 'PGD']:
        overlap = calculate_overlap(test_l2['Clean'], test_l2[name])
        print(f'  {name}: {overlap:.4f}')

if __name__ == '__main__':
    main()

