import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

class LinfinityBIMAttack:
    """
    Basic Iterative Method (BIM) attack with Linfinity norm
    记录攻击迭代次数作为攻击成本
    基于attack-as-detection/attacks_method/iterative_projected_gradient.py实现
    """
    def __init__(self, model, eps=0.1, stepsize=0.05, max_iter=100, device='cuda'):
        self.model = model
        self.eps = eps
        self.stepsize = stepsize
        self.max_iter = max_iter
        self.device = device
        self.model.eval()

    def _clip_perturbation(self, perturbation, epsilon):
        min_, max_ = 0, 1
        s = max_ - min_
        clipped = torch.clamp(perturbation, -epsilon * s, epsilon * s)
        return clipped

    def __call__(self, images, labels):
        """
        执行BIM攻击
        Args:
            images: 输入图像
            labels: 目标标签
        Returns:
            adv_images: 对抗样本
            success: 攻击是否成功
            attack_cost: 攻击迭代次数（成本）
        """
        images = images.to(self.device)
        labels = labels.to(self.device)

        original = images.clone().detach()
        adv_images = images.clone().detach()

        success = False
        attack_cost = self.max_iter

        for attack_iter in range(self.max_iter):
            adv_images.requires_grad = True

            outputs = self.model(adv_images)
            loss = nn.CrossEntropyLoss()(outputs, labels)

            self.model.zero_grad()
            loss.backward()

            grad = adv_images.grad
            grad = torch.sign(grad)

            adv_images = adv_images.detach() + self.stepsize * grad

            perturbation = adv_images - original
            perturbation = self._clip_perturbation(perturbation, self.eps)
            adv_images = original + perturbation

            adv_images = torch.clamp(adv_images, 0, 1)

            with torch.no_grad():
                adv_outputs = self.model(adv_images)
                pred = adv_outputs.argmax(dim=1)
                if pred != labels:
                    success = True
                    attack_cost = attack_iter + 1
                    break

        return adv_images, success, attack_cost


class L2BIMAttack:
    """
    BIM attack with L2 norm clipping
    记录攻击迭代次数作为攻击成本
    基于attack-as-detection/attacks_method/iterative_projected_gradient.py实现
    """
    def __init__(self, model, eps=0.3, stepsize=0.05, max_iter=100, device='cuda'):
        self.model = model
        self.eps = eps
        self.stepsize = stepsize
        self.max_iter = max_iter
        self.device = device
        self.model.eval()

    def _clip_perturbation(self, perturbation, epsilon):
        batch_size = perturbation.shape[0]
        perturbation_flat = perturbation.view(batch_size, -1)
        norm = torch.norm(perturbation_flat, p=2, dim=1, keepdim=True)
        norm = torch.clamp(norm, min=1e-12)
        
        # 修正：移除 *255
        # 原论文中epsilon是相对于[0,1]范围的
        factor = torch.min(torch.ones_like(norm), epsilon / norm)
        
        perturbation_flat = perturbation_flat * factor
        return perturbation_flat.view_as(perturbation)

    def __call__(self, images, labels):
        """
        执行BIM攻击
        Args:
            images: 输入图像
            labels: 目标标签
        Returns:
            adv_images: 对抗样本
            success: 攻击是否成功
            attack_cost: 攻击迭代次数（成本）
        """
        images = images.to(self.device)
        labels = labels.to(self.device)

        original = images.clone().detach()
        adv_images = images.clone().detach()

        success = False
        attack_cost = self.max_iter

        for attack_iter in range(self.max_iter):
            adv_images.requires_grad = True

            outputs = self.model(adv_images)
            loss = nn.CrossEntropyLoss()(outputs, labels)

            self.model.zero_grad()
            loss.backward()

            grad = adv_images.grad
            grad = grad / torch.sqrt(torch.mean(torch.square(grad)) + 1e-12)

            adv_images = adv_images.detach() + self.stepsize * grad

            perturbation = adv_images - original
            perturbation = self._clip_perturbation(perturbation, self.eps)
            adv_images = original + perturbation

            adv_images = torch.clamp(adv_images, 0, 1)

            with torch.no_grad():
                adv_outputs = self.model(adv_images)
                pred = adv_outputs.argmax(dim=1)
                if pred != labels:
                    success = True
                    attack_cost = attack_iter + 1
                    break

        return adv_images, success, attack_cost


class LinfinityBIMAttackWithEarlyStop:
    """
    BIM attack with Linfinity norm and early stopping
    记录攻击迭代次数作为攻击成本
    基于attack-as-detection/attacks_method/iterative_projected_gradient.py实现
    """
    def __init__(self, model, eps=0.1, stepsize=0.05, max_iter=100, device='cuda'):
        self.model = model
        self.eps = eps
        self.stepsize = stepsize
        self.max_iter = max_iter
        self.device = device
        self.model.eval()

    def _clip_perturbation(self, perturbation, epsilon):
        min_, max_ = 0, 1
        s = max_ - min_
        clipped = torch.clamp(perturbation, -epsilon * s, epsilon * s)
        return clipped

    def __call__(self, images, labels, return_early=True):
        """
        执行BIM攻击
        Args:
            images: 输入图像
            labels: 目标标签
            return_early: 是否在首次成功时返回
        Returns:
            adv_images: 对抗样本
            success: 攻击是否成功
            attack_cost: 攻击迭代次数（成本）
        """
        images = images.to(self.device)
        labels = labels.to(self.device)

        original = images.clone().detach()
        adv_images = images.clone().detach()

        success = False
        attack_cost = self.max_iter

        for attack_iter in range(self.max_iter):
            adv_images.requires_grad = True

            outputs = self.model(adv_images)
            loss = nn.CrossEntropyLoss()(outputs, labels)

            self.model.zero_grad()
            loss.backward()

            grad = adv_images.grad
            grad = torch.sign(grad)

            adv_images = adv_images.detach() + self.stepsize * grad

            perturbation = adv_images - original
            perturbation = self._clip_perturbation(perturbation, self.eps)
            adv_images = original + perturbation

            adv_images = torch.clamp(adv_images, 0, 1)

            with torch.no_grad():
                adv_outputs = self.model(adv_images)
                pred = adv_outputs.argmax(dim=1)
                if pred != labels:
                    success = True
                    attack_cost = attack_iter + 1
                    if return_early:
                        break

        return adv_images, success, attack_cost


class L2BIMAttackWithEarlyStop:
    """
    BIM attack with L2 norm clipping and early stopping
    记录攻击迭代次数作为攻击成本
    基于attack-as-detection/attacks_method/iterative_projected_gradient.py实现
    """
    def __init__(self, model, eps=0.3, stepsize=0.05, max_iter=100, device='cuda'):
        self.model = model
        self.eps = eps
        self.stepsize = stepsize
        self.max_iter = max_iter
        self.device = device
        self.model.eval()

    def _clip_perturbation(self, perturbation, epsilon):
        batch_size = perturbation.shape[0]
        perturbation_flat = perturbation.view(batch_size, -1)
        norm = torch.norm(perturbation_flat, p=2, dim=1, keepdim=True)
        norm = torch.clamp(norm, min=1e-12)
        
        # 修正：移除 *255
        # 原论文中epsilon是相对于[0,1]范围的
        factor = torch.min(torch.ones_like(norm), epsilon / norm)
        
        perturbation_flat = perturbation_flat * factor
        return perturbation_flat.view_as(perturbation)

    def __call__(self, images, labels, return_early=True):
        """
        执行BIM攻击
        Args:
            images: 输入图像
            labels: 目标标签
            return_early: 是否在首次成功时返回
        Returns:
            adv_images: 对抗样本
            success: 攻击是否成功
            attack_cost: 攻击迭代次数（成本）
        """
        images = images.to(self.device)
        labels = labels.to(self.device)

        original = images.clone().detach()
        adv_images = images.clone().detach()

        success = False
        attack_cost = self.max_iter

        for attack_iter in range(self.max_iter):
            adv_images.requires_grad = True

            outputs = self.model(adv_images)
            loss = nn.CrossEntropyLoss()(outputs, labels)

            self.model.zero_grad()
            loss.backward()

            grad = adv_images.grad
            grad = grad / torch.sqrt(torch.mean(torch.square(grad)) + 1e-12)

            adv_images = adv_images.detach() + self.stepsize * grad

            perturbation = adv_images - original
            perturbation = self._clip_perturbation(perturbation, self.eps)
            adv_images = original + perturbation

            adv_images = torch.clamp(adv_images, 0, 1)

            with torch.no_grad():
                adv_outputs = self.model(adv_images)
                pred = adv_outputs.argmax(dim=1)
                if pred != labels:
                    success = True
                    attack_cost = attack_iter + 1
                    if return_early:
                        break

        return adv_images, success, attack_cost
