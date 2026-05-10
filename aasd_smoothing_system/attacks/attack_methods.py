import torch
import numpy as np
from tqdm import tqdm

class AttackMethods:
    def __init__(self, model, device='cuda'):
        """
        初始化攻击方法
        Args:
            model: 要攻击的模型
            device: 设备，默认为'cuda'
        """
        self.model = model
        self.device = device
    
    def calculate_attack_iterations(self, x, y, attack_method='bim', max_iterations=1000):
        """
        批量计算攻击迭代次数
        Args:
            x: 输入图像 [batch_size, channels, height, width]
            y: 真实标签 [batch_size]
            attack_method: 攻击方法，支持 'bim' (L∞ PGD), 'bim2' (L2 PGD)
            max_iterations: 最大迭代次数
        Returns:
            attack_iterations: 攻击迭代次数列表
        """
        batch_size = x.shape[0]
        attack_iterations = []
        
        # 批量处理
        x = x.to(self.device)
        y = y.to(self.device)
        
        # 批量预测
        original_preds = self.model(x).argmax(dim=1)
        
        for i in range(batch_size):
            if original_preds[i] != y[i]:
                # 已经被错误分类，返回0
                attack_iterations.append(0)
                continue
            
            # 手动执行PGD攻击，记录第一次成功的迭代次数
            x_i = x[i:i+1]
            y_i = y[i:i+1]
            adv_x = x_i.clone()
            success = False
            iter_count = 0
            
            if attack_method == 'bim':
                # L∞ PGD攻击
                eps = 0.1
                alpha = 0.005
                
                for iter in range(max_iterations):
                    iter_count += 1
                    adv_x.requires_grad_(True)
                    output = self.model(adv_x)
                    loss = torch.nn.CrossEntropyLoss()(output, y_i)
                    loss.backward()
                    
                    # 计算梯度并更新
                    grad = adv_x.grad.sign()
                    adv_x = adv_x + alpha * grad
                    adv_x = torch.clamp(adv_x, 0.0, 1.0)
                    adv_x = torch.min(torch.max(adv_x, x_i - eps), x_i + eps)
                    adv_x = adv_x.detach()
                    
                    # 检查是否成功
                    current_pred = self.model(adv_x).argmax(dim=1)
                    if current_pred != y_i:
                        success = True
                        break
            elif attack_method == 'bim2':
                # L2 PGD攻击
                eps = 0.05
                alpha = 0.001
                
                for iter in range(max_iterations):
                    iter_count += 1
                    adv_x.requires_grad_(True)
                    output = self.model(adv_x)
                    loss = torch.nn.CrossEntropyLoss()(output, y_i)
                    loss.backward()
                    
                    # 计算梯度并更新
                    grad = adv_x.grad
                    grad_norm = torch.norm(grad, p=2)
                    if grad_norm > 0:
                        grad = grad / grad_norm
                    adv_x = adv_x + alpha * grad
                    
                    # 裁剪到L2球内
                    delta = adv_x - x_i
                    delta_norm = torch.norm(delta, p=2)
                    if delta_norm > eps:
                        delta = delta * eps / delta_norm
                        adv_x = x_i + delta
                    adv_x = torch.clamp(adv_x, 0.0, 1.0)
                    adv_x = adv_x.detach()
                    
                    # 检查是否成功
                    current_pred = self.model(adv_x).argmax(dim=1)
                    if current_pred != y_i:
                        success = True
                        break
            else:
                raise ValueError(f"Unsupported attack method: {attack_method}")
            
            if success:
                attack_iterations.append(iter_count)
            else:
                attack_iterations.append(max_iterations)
        
        return attack_iterations
