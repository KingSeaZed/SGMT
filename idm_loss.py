import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class IDMMD(nn.Module):
    """
    Intermediate Domain Maximum Mean Discrepancy Loss
    用于计算RGB和IR特征之间的最大均值差异损失
    """
    def __init__(self, kernel_type='rbf', kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        super(IDMMD, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = fix_sigma
        self.kernel_type = kernel_type

    def guassian_kernel(self, source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)
        total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        L2_distance = ((total0-total1)**2).sum(2)
        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples**2-n_samples)
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul**i) for i in range(kernel_num)]
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
        return sum(kernel_val)

    def linear_mmd2(self, f_of_X, f_of_Y):
        loss = 0.0
        delta = f_of_X.float().mean(0) - f_of_Y.float().mean(0)
        loss = delta.dot(delta.T)
        return loss

    def forward(self, source, target, labels):
        """
        计算RGB和IR特征之间的MMD损失
        Args:
            source: RGB特征 [B, D]
            target: IR特征 [B, D]  
            labels: 标签 [B]
        """
        if self.kernel_type == 'linear':
            return self.linear_mmd2(source, target)
        elif self.kernel_type == 'rbf':
            batch_size = int(source.size()[0])
            kernels = self.guassian_kernel(source, target,
                                         kernel_mul=self.kernel_mul,
                                         kernel_num=self.kernel_num,
                                         fix_sigma=self.fix_sigma)
            XX = kernels[:batch_size, :batch_size]
            YY = kernels[batch_size:, batch_size:]
            XY = kernels[:batch_size, batch_size:]
            YX = kernels[batch_size:, :batch_size]
            loss = torch.mean(XX + YY - XY - YX)
            return loss


class BridgeProbLoss(nn.Module):
    """
    Bridge Probability Loss for intermediate modality
    用于中间模态的桥接概率损失
    """
    def __init__(self, num_classes, temperature=0.1):
        super(BridgeProbLoss, self).__init__()
        self.num_classes = num_classes
        self.temperature = temperature
        self.ce_loss = nn.CrossEntropyLoss()
        
    def forward(self, logits, labels, bridge_probs):
        """
        Args:
            logits: 三模态分类输出 [3B, num_classes] (RGB, IR, Bridge)
            labels: 标签 [2B] (RGB和IR使用相同标签)
            bridge_probs: 桥接概率权重 [B] 
        """
        batch_size = labels.size(0) // 2
        

        rgb_logits = logits[:batch_size]
        ir_logits = logits[batch_size:2*batch_size]
        bridge_logits = logits[2*batch_size:]
        

        rgb_labels = labels[:batch_size]
        ir_labels = labels[batch_size:]
        

        ce_loss_rgb = self.ce_loss(rgb_logits, rgb_labels)
        ce_loss_ir = self.ce_loss(ir_logits, ir_labels)
        ce_loss_bridge = self.ce_loss(bridge_logits, rgb_labels)
        
        ce_loss = (ce_loss_rgb + ce_loss_ir + ce_loss_bridge) / 3
        


        bridge_prob_loss = torch.mean(bridge_probs * F.cross_entropy(bridge_logits, rgb_labels, reduction='none'))
        
        return ce_loss, bridge_prob_loss


class IntermediateModalityLoss(nn.Module):
    """
    综合的中间模态损失函数
    """
    def __init__(self, num_classes, lambda_mmd=1.0, lambda_bridge=0.2):
        super(IntermediateModalityLoss, self).__init__()
        self.idmmd = IDMMD()
        self.bridge_loss = BridgeProbLoss(num_classes)
        self.lambda_mmd = lambda_mmd
        self.lambda_bridge = lambda_bridge
        
    def forward(self, rgb_feat, ir_feat, logits, labels, bridge_probs):
        """
        Args:
            rgb_feat: RGB特征 [B, D]
            ir_feat: IR特征 [B, D]
            logits: 三模态分类输出 [3B, num_classes]
            labels: 标签 [2B]
            bridge_probs: 桥接概率 [B]
        """

        mmd_loss = self.idmmd(rgb_feat, ir_feat, labels[:labels.size(0)//2])
        

        ce_loss, bridge_prob_loss = self.bridge_loss(logits, labels, bridge_probs)
        
        total_loss = ce_loss + self.lambda_mmd * mmd_loss + self.lambda_bridge * bridge_prob_loss
        
        return total_loss, mmd_loss, bridge_prob_loss