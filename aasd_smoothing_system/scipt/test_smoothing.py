import torch
import torch.nn as nn
import numpy as np
import os
from scipy.stats import norm
from statsmodels.stats.proportion import proportion_confint
class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(16*4*4, 120)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(120, 84)
        self.relu4 = nn.ReLU()
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu3(x)
        x = self.fc2(x)
        x = self.relu4(x)
        x = self.fc3(x)
        return x

class Smooth(object):
    """A smoothed classifier g """

    # to abstain, Smooth returns this int
    ABSTAIN = -1

    def __init__(self, base_classifier: torch.nn.Module, num_classes: int, sigma: float):
        """
        :param base_classifier: maps from [batch x channel x height x width] to [batch x num_classes]
        :param num_classes: 
        :param sigma: the noise level hyperparameter
        """
        self.base_classifier = base_classifier
        self.num_classes = num_classes
        self.sigma = sigma

    def certify(self, x: torch.tensor, n0: int, n: int, alpha: float, batch_size: int) -> (int, float):
        """ Monte Carlo algorithm for certifying that g's prediction around x is constant within some L2 radius.
        With probability at least 1 - alpha, the class returned by this method will equal g(x), and g's prediction will
        robust within a L2 ball of radius R around x.

        :param x: the input [channel x height x width]
        :param n0: the number of Monte Carlo samples to use for selection
        :param n: the number of Monte Carlo samples to use for estimation
        :param alpha: the failure probability
        :param batch_size: batch size to use when evaluating the base classifier
        :return: (predicted class, certified radius)
                 in the case of abstention, the class will be ABSTAIN and the radius 0.
        """
        self.base_classifier.eval()
        # draw samples of f(x+ epsilon)
        counts_selection = self._sample_noise(x, n0, batch_size)
        # use these samples to take a guess at the top class
        cAHat = counts_selection.argmax().item()
        # draw more samples of f(x + epsilon)
        counts_estimation = self._sample_noise(x, n, batch_size)
        # use these samples to estimate a lower bound on pA
        nA = counts_estimation[cAHat].item()
        pABar = self._lower_confidence_bound(nA, n, alpha)
        if pABar < 0.5:
            return Smooth.ABSTAIN, 0.0
        else:
            radius = self.sigma * norm.ppf(pABar)
            return cAHat, radius

    def predict(self, x: torch.tensor, n: int, alpha: float, batch_size: int) -> int:
        """ Monte Carlo algorithm for evaluating the prediction of g at x.  With probability at least 1 - alpha, the
        class returned by this method will equal g(x).

        This function uses the hypothesis test described in https://arxiv.org/abs/1610.03944
        for identifying the top category of a multinomial distribution.

        :param x: the input [channel x height x width]
        :param n: the number of Monte Carlo samples to use
        :param alpha: the failure probability
        :param batch_size: batch size to use when evaluating the base classifier
        :return: the predicted class, or ABSTAIN
        """
        self.base_classifier.eval()
        counts = self._sample_noise(x, n, batch_size)
        top2 = counts.argsort()[::-1][:2]
        count1 = counts[top2[0]]
        count2 = counts[top2[1]]
        # 使用binomtest替代binom_test
        from scipy.stats import binomtest
        if binomtest(count1, count1 + count2, p=0.5).pvalue > alpha:
            return Smooth.ABSTAIN
        else:
            return top2[0]

    def _sample_noise(self, x: torch.tensor, num: int, batch_size) -> np.ndarray:
        """ Sample the base classifier's prediction under noisy corruptions of the input x.

        :param x: the input [channel x width x height]
        :param num: number of samples to collect
        :param batch_size:
        :return: an ndarray[int] of length num_classes containing the per-class counts
        """
        from math import ceil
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
        """ Returns a (1 - alpha) lower confidence bound on a bernoulli proportion.

        This function uses the Clopper-Pearson method.

        :param NA: the number of "successes"
        :param N: the number of total draws
        :param alpha: the confidence level
        :return: a lower bound on the binomial proportion which holds true w.p at least (1 - alpha) over the samples
        """
        return proportion_confint(NA, N, alpha=2 * alpha, method="beta")[0]



def main():
    # 设置参数
    sigma = 0.25  # 噪声水平
    n0 = 100      # 选择阶段的样本数
    n = 10000     # 估计阶段的样本数
    alpha = 0.001 # 失败概率
    batch_size = 100
    num_classes = 10
    
    # 加载模型
    print("Loading model...", flush=True)
    model = LeNet().to('cuda')
    model.load_state_dict(torch.load('models/lenet_model.pth', map_location='cuda'))
    model.eval()
    print("Model loaded!")
    
    # 创建平滑分类器
    smooth = Smooth(model, num_classes, sigma)
    
    # 测试样本目录
    test_dir = 'adv_samples/test'
    sample_files = [
        'autoattack_eps0.1.pth',
        'bim_eps0.1.pth', 
        'clean_eps0.1.pth',
        'deepfool_eps0.1.pth',
        'fgsm_eps0.1.pth',
        'pgd_eps0.1.pth'
    ]
    
    # 结果存储
    results = {}
    
    for file_name in sample_files:
        file_path = os.path.join(test_dir, file_name)
        print(f"\nProcessing {file_name}...", flush=True)
        
        # 加载样本
        data = torch.load(file_path)
        adv_images = data['adv_images']
        labels = data['labels']
        success_mask = data['success_mask']
        
        # 只处理前1000个样本
        adv_images = adv_images[:1000]
        labels = labels[:1000]
        success_mask = success_mask[:1000]
        
        # 统计信息
        total_samples = len(adv_images)
        attack_success = success_mask.sum().item()
        print(f"  Total samples: {total_samples}")
        print(f"  Attack success: {attack_success} ({attack_success/total_samples*100:.2f}%)")
        
        # 存储每个样本的结果
        sample_results = []
        
        for i in range(total_samples):
            if i % 100 == 0:
                print(f"  Processed {i}/{total_samples} samples...", flush=True)
            
            x = adv_images[i].to('cuda')
            true_label = labels[i].item()
            is_attacked = success_mask[i].item()
            
            # 预测
            pred = smooth.predict(x, n, alpha, batch_size)
            
            # 认证
            cert_class, radius = smooth.certify(x, n0, n, alpha, batch_size)
            
            # 记录结果
            sample_results.append({
                'index': i,
                'true_label': true_label,
                'is_attacked': is_attacked,
                'prediction': pred,
                'certified_class': cert_class,
                'certified_radius': radius,
                'correct': pred == true_label if pred != Smooth.ABSTAIN else False
            })
        
        # 计算统计信息
        correct_predictions = sum(1 for r in sample_results if r['correct'])
        certified_samples = sum(1 for r in sample_results if r['certified_class'] != Smooth.ABSTAIN)
        
        print(f"  Correct predictions: {correct_predictions} ({correct_predictions/total_samples*100:.2f}%)")
        print(f"  Certified samples: {certified_samples} ({certified_samples/total_samples*100:.2f}%)")
        
        # 保存结果
        results[file_name] = {
            'total_samples': total_samples,
            'attack_success': attack_success,
            'correct_predictions': correct_predictions,
            'certified_samples': certified_samples,
            'sample_results': sample_results
        }
    
    # 保存所有结果
    import pickle
    os.makedirs('smoothing_results', exist_ok=True)
    with open('smoothing_results/lenet_smoothing_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    
    print("\nSmoothing evaluation completed!")
    print("Results saved to smoothing_results/lenet_smoothing_results.pkl")

if __name__ == '__main__':
    main()