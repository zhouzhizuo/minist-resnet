import torch
import torch.nn as nn
import foolbox as fb
import numpy as np
from typing import Optional, Tuple


class FoolboxBIMAttack:
    """
    基于 Foolbox 3.x 的 BIM/PGD 攻击，记录迭代次数
    行为与原 iterative_projected_gradient.py 保持一致
    
    对应原代码中的:
    - LinfinityBasicIterativeAttack (BIM)
    - ProjectedGradientDescentAttack (PGD)
    """
    
    def __init__(
        self,
        model: nn.Module,
        norm: str = 'linf',           # 'linf' 或 'l2'
        eps: float = 0.1,              # 对应原 epsilon
        stepsize: float = 0.01,        # 对应原 stepsize
        iterations: int = 40,          # 对应原 iterations
        random_start: bool = False,    # 对应原 random_start
        return_early: bool = True,     # 对应原 return_early
        device: str = 'cuda',
        smooth_classifier = None,       # 用于判断攻击是否成功的平滑分类器
        use_smooth_grad = False         # 是否使用平滑分类器计算梯度
    ):
        self.model = model.eval()
        self.norm = norm
        self.eps = eps
        self.stepsize = stepsize
        self.iterations = iterations
        self.random_start = random_start
        self.return_early = return_early
        self.device = device
        self.smooth_classifier = smooth_classifier
        self.use_smooth_grad = use_smooth_grad
        
        # 创建 Foolbox 模型（bounds=(0,1) 与原代码 min_=0, max_=1 一致）
        self.fmodel = fb.PyTorchModel(model, bounds=(0, 1))
        
        # 根据 norm 选择对应的攻击器
        if norm == 'linf':
            self.attack = fb.attacks.LinfProjectedGradientDescentAttack(
                abs_stepsize=stepsize,
                steps=iterations,
                random_start=random_start,
                rel_stepsize=None  # 使用绝对步长
            )
        elif norm == 'l2':
            self.attack = fb.attacks.L2ProjectedGradientDescentAttack(
                abs_stepsize=stepsize,
                steps=iterations,
                random_start=random_start,
                rel_stepsize=None
            )
        else:
            raise ValueError(f"Unsupported norm: {norm}")
    
    def __call__(
        self, 
        images: torch.Tensor, 
        labels: torch.Tensor,
        original_pred: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        执行攻击并记录每个样本的迭代次数
        
        Args:
            images: [B, C, H, W] 输入图像
            labels: [B] 目标标签（untargeted攻击时使用原始标签）
            original_pred: [B] 模型的原始预测类别，如果为None则自动计算
        
        Returns:
            adv_images: [B, C, H, W] 对抗样本
            success: [B] 是否攻击成功
            attack_cost: [B] 攻击迭代次数
        """
        images = images.to(self.device)
        labels = labels.to(self.device)
        batch_size = images.shape[0]
        
        # 获取模型的原始预测类别
        if original_pred is None:
            with torch.no_grad():
                original_output = self.model(images)
                original_pred = original_output.argmax(dim=1)
        else:
            original_pred = original_pred.to(self.device)
        
        # 初始化
        original = images.clone()
        adv_images = images.clone()
        
        # 状态跟踪
        success = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        attack_cost = torch.full((batch_size,), self.iterations, dtype=torch.int32, device=self.device)
        active = torch.ones(batch_size, dtype=torch.bool, device=self.device)  # 所有样本都需要攻击
        
        # 随机初始化（与原代码 random_start 行为一致）
        if self.random_start and active.any():
            # 生成均匀噪声，范围 [-eps, eps]
            noise = (torch.rand_like(adv_images) * 2 - 1) * self.eps
            adv_images = original + noise
            
            # L2 范数需要投影回 epsilon 球内
            if self.norm == 'l2':
                perturbation = adv_images - original
                perturbation = self._clip_perturbation_l2(perturbation, self.eps)
                adv_images = original + perturbation
            
            adv_images = torch.clamp(adv_images, 0, 1)
        
        # 迭代攻击
        for i in range(self.iterations):
            if not active.any():
                break
            
            adv_images.requires_grad_(True)
            
            # 计算梯度
            if self.use_smooth_grad and self.smooth_classifier is not None:
                # 使用平滑分类器计算梯度（通过蒙特卡洛采样）
                grad = torch.zeros_like(adv_images)
                num_samples = 10  # 采样次数
                
                # 先 detach 避免计算图累积
                adv_images_detached = adv_images.detach()
                
                for _ in range(num_samples):
                    noise = torch.randn_like(adv_images_detached) * self.smooth_classifier.sigma
                    noisy_images = adv_images_detached + noise
                    noisy_images.requires_grad_(True)
                    
                    loss = nn.CrossEntropyLoss()(self.model(noisy_images), original_pred)
                    sample_grad = torch.autograd.grad(loss, noisy_images)[0]
                    grad += sample_grad / num_samples
                    
                    # 清理计算图
                    del noisy_images, loss, sample_grad
                    torch.cuda.empty_cache()
                
                # 与原代码一致：梯度乘以 (max_ - min_) = 1
                grad = grad * 1.0
            else:
                # 使用基分类器计算梯度（与原代码 a.gradient() 行为一致）
                loss = nn.CrossEntropyLoss()(self.fmodel(adv_images), original_pred)
                grad = torch.autograd.grad(loss, adv_images)[0]
                # 与原代码一致：梯度乘以 (max_ - min_) = 1，不做任何取反！
            
            with torch.no_grad():
                # 根据范数处理梯度（与原代码 _gradient 方法一致）
                if self.norm == 'linf':
                    grad = torch.sign(grad)
                elif self.norm == 'l2':
                    # L2 梯度归一化（使用 RMS norm，与原代码 L2GradientMixin 一致）
                    grad_flat = grad.view(batch_size, -1)
                    grad_rms = torch.norm(grad_flat, p=2, dim=1, keepdim=True) / np.sqrt(grad_flat.shape[1])
                    grad_rms = torch.clamp(grad_rms, min=1e-12)
                    grad = grad / grad_rms.view(batch_size, *([1] * (grad.dim() - 1)))
                
                # 应用步长
                adv_images = adv_images + self.stepsize * grad
                
                # 裁剪扰动（与原代码 _clip_perturbation 一致）
                perturbation = adv_images - original
                if self.norm == 'linf':
                    perturbation = torch.clamp(perturbation, -self.eps, self.eps)
                elif self.norm == 'l2':
                    perturbation = self._clip_perturbation_l2(perturbation, self.eps)
                
                adv_images = original + perturbation
                adv_images = torch.clamp(adv_images, 0, 1)
                
                # 检查哪些样本攻击成功
                if self.smooth_classifier is not None:
                    # 使用平滑分类器判断攻击是否成功
                    newly_success = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
                    for idx in range(batch_size):
                        if active[idx]:
                            pred = self.smooth_classifier.predict(adv_images[idx], n=100, alpha=0.01, batch_size=100)
                            if pred != original_pred[idx].item():
                                newly_success[idx] = True
                else:
                    # 使用基分类器判断
                    adv_preds = self.model(adv_images).argmax(dim=1)
                    newly_success = active & (adv_preds != original_pred)
                
                success[newly_success] = True
                attack_cost[newly_success] = i + 1
                
                if self.return_early:
                    active = active & ~newly_success
        
        return adv_images, success, attack_cost
    
    def _clip_perturbation_l2(self, perturbation: torch.Tensor, epsilon: float) -> torch.Tensor:
        """
        L2 范数投影，与原代码 L2ClippingMixin._clip_perturbation 一致
        
        原代码逻辑:
            norm = sqrt(mean(square(perturbation)))
            factor = min(1, epsilon * s / norm)
            return perturbation * factor
        """
        batch_size = perturbation.shape[0]
        perturbation_flat = perturbation.view(batch_size, -1)
        # 使用 RMS norm（与原代码 mean 一致）
        norm = torch.norm(perturbation_flat, p=2, dim=1, keepdim=True) / np.sqrt(perturbation_flat.shape[1])
        norm = torch.clamp(norm, min=1e-12)
        
        # epsilon 已经是相对于 [0,1] 范围的值（s = 1）
        factor = torch.min(torch.ones_like(norm), epsilon / norm)
        
        perturbation_flat = perturbation_flat * factor
        return perturbation_flat.view_as(perturbation)


class FoolboxBIMAttackBatch:
    """
    批量处理版本，用于高效测试大量样本
    """
    
    def __init__(self, attack: FoolboxBIMAttack, batch_size: int = 50):
        self.attack = attack
        self.batch_size = batch_size
    
    def attack_dataset(
        self, 
        images: torch.Tensor, 
        labels: torch.Tensor
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        批量攻击整个数据集
        
        Returns:
            all_success: [N] 每个样本是否成功
            all_costs: [N] 每个样本的攻击成本
        """
        all_success = []
        all_costs = []
        
        num_batches = (len(images) + self.batch_size - 1) // self.batch_size
        
        for i in range(num_batches):
            start = i * self.batch_size
            end = min((i + 1) * self.batch_size, len(images))
            
            batch_images = images[start:end]
            batch_labels = labels[start:end]
            
            _, success, costs = self.attack(batch_images, batch_labels)
            
            all_success.extend(success.cpu().numpy().tolist())
            all_costs.extend(costs.cpu().numpy().tolist())
        
        return np.array(all_success), np.array(all_costs)


# 使用示例
if __name__ == '__main__':
    # 加载模型
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(28*28, 128),
        nn.ReLU(),
        nn.Linear(128, 10)
    ).to('cuda')
    
    model.load_state_dict(torch.load('models/base_model.pth'))
    model.eval()
    
    # 创建攻击器（与原代码参数一致）
    bim_linf = FoolboxBIMAttack(
        model, 
        norm='linf',
        eps=0.1,           # 原 epsilon
        stepsize=0.01,     # 原 stepsize (PGD 默认)
        iterations=40,     # 原 iterations (PGD 默认)
        random_start=False,
        return_early=True,
        device='cuda'
    )
    
    bim_l2 = FoolboxBIMAttack(
        model,
        norm='l2',
        eps=0.3,           # L2 通常用更大的 epsilon
        stepsize=0.05,
        iterations=10,     # BIM 默认 10 次
        random_start=False,
        return_early=True,
        device='cuda'
    )
    
    # 测试
    test_images = torch.randn(10, 1, 28, 28).clamp(0, 1).to('cuda')
    test_labels = torch.randint(0, 10, (10,)).to('cuda')
    
    adv, success, costs = bim_linf(test_images, test_labels)
    print(f"Success: {success}")
    print(f"Costs: {costs}")