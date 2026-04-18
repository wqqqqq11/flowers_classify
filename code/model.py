import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import math


class GeM(nn.Module):
    """Generalized Mean Pooling - 可学习的池化层
    p=1: Average Pooling
    p=infinity: Max Pooling
    """
    def __init__(self, p=3, eps=1e-6):
        super(GeM, self).__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return self.gem(x, p=self.p, eps=self.eps)

    def gem(self, x, p=3, eps=1e-6):
        return F.avg_pool2d(x.clamp(min=eps).pow(p), (x.size(-2), x.size(-1))).pow(1. / p)

    def __repr__(self):
        return self.__class__.__name__ + \
               '(' + 'p=' + '{:.4f}'.format(self.p.data.tolist()[0]) + \
               ', ' + 'eps=' + str(self.eps) + ')'


class ECAAttention(nn.Module):
    """ECA注意力机制"""

    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log(channels, 2) + b) / gamma))
        k = t if t % 2 else t + 1

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2))
        y = y.transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)


class FlowerClassifier(nn.Module):
    """优化的花卉分类模型 - 使用GeM Pooling和内部集成"""

    def __init__(self, model_name='convnext_tiny', num_classes=100,
                 pretrained=True, dropout=0.0, use_attention=True, drop_path_rate=0.0):
        super().__init__()

        # 主干特征提取网络
        # 增加 drop_path_rate (Stochastic Depth) 提升正则化效果
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            drop_path_rate=drop_path_rate
        )

        feature_info = self.backbone.feature_info
        self.feature_dims = [f['num_chs'] for f in feature_info]

        self.use_attention = use_attention
        self.use_gradient_checkpointing = False

        if use_attention:
            self.attention1 = ECAAttention(self.feature_dims[-4])
            self.attention2 = ECAAttention(self.feature_dims[-3])
            self.attention3 = ECAAttention(self.feature_dims[-2])
            self.attention4 = ECAAttention(self.feature_dims[-1])

        # 使用 GeM 替代简单的 Avg/Max Pool
        self.gem_pool = GeM()

        # 特征融合维度 (GeM输出维度与通道数一致，不再乘以2)
        fusion_dim = sum(self.feature_dims[-4:])

        # ===== 多头分类器 (Internal Ensemble) =====
        # 减少 Dropout，因为 backbone 已经有 drop_path
        self.classifier1 = nn.Sequential(
            nn.Linear(fusion_dim, 2048),
            nn.BatchNorm1d(2048),
            nn.GELU(),
            nn.Linear(2048, num_classes)
        )

        self.classifier2 = nn.Sequential(
            nn.Linear(fusion_dim, 2048),
            nn.BatchNorm1d(2048),
            nn.GELU(),
            nn.Linear(2048, num_classes)
        )

        self.classifier3 = nn.Sequential(
            nn.Linear(fusion_dim, 2048),
            nn.BatchNorm1d(2048),
            nn.GELU(),
            nn.Linear(2048, num_classes)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """初始化分类头权重"""
        for m in list(self.classifier1.modules()) + \
                 list(self.classifier2.modules()) + \
                 list(self.classifier3.modules()):
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def set_gradient_checkpointing(self, enable=True):
        self.use_gradient_checkpointing = enable

    def forward(self, x):
        features = self.backbone(x)

        f1 = features[-4]
        f2 = features[-3]
        f3 = features[-2]
        f4 = features[-1]

        if self.use_attention:
            if self.use_gradient_checkpointing and self.training:
                from torch.utils.checkpoint import checkpoint
                f1 = checkpoint(self.attention1, f1, use_reentrant=False)
                f2 = checkpoint(self.attention2, f2, use_reentrant=False)
                f3 = checkpoint(self.attention3, f3, use_reentrant=False)
                f4 = checkpoint(self.attention4, f4, use_reentrant=False)
            else:
                f1 = self.attention1(f1)
                f2 = self.attention2(f2)
                f3 = self.attention3(f3)
                f4 = self.attention4(f4)

        # 使用 GeM 池化
        f1_pool = self.gem_pool(f1).flatten(1)
        f2_pool = self.gem_pool(f2).flatten(1)
        f3_pool = self.gem_pool(f3).flatten(1)
        f4_pool = self.gem_pool(f4).flatten(1)

        fused_features = torch.cat([f1_pool, f2_pool, f3_pool, f4_pool], dim=1)

        if self.use_gradient_checkpointing and self.training:
            from torch.utils.checkpoint import checkpoint
            out1 = checkpoint(self.classifier1, fused_features, use_reentrant=False)
            out2 = checkpoint(self.classifier2, fused_features, use_reentrant=False)
            out3 = checkpoint(self.classifier3, fused_features, use_reentrant=False)
        else:
            out1 = self.classifier1(fused_features)
            out2 = self.classifier2(fused_features)
            out3 = self.classifier3(fused_features)

        output = (out1 + out2 + out3) / 3.0

        return output


def create_model(config):
    """根据配置创建模型"""
    model = FlowerClassifier(
        model_name=config['model']['name'],
        num_classes=config['model']['num_classes'],
        pretrained=config['model']['pretrained'],
        dropout=config['model'].get('dropout', 0.0),
        use_attention=config['model']['use_attention'],
        drop_path_rate=config['model'].get('drop_path_rate', 0.0)
    )

    if config['training'].get('use_gradient_checkpointing', False):
        model.set_gradient_checkpointing(True)

    return model


class LabelSmoothingCrossEntropy(nn.Module):
    """标签平滑交叉熵损失 - 支持类别权重"""

    def __init__(self, epsilon=0.1, class_weights=None):
        super().__init__()
        self.epsilon = epsilon
        self.class_weights = class_weights  # 类别权重张量

    def forward(self, output, target):
        n_classes = output.size(-1)
        log_probs = F.log_softmax(output, dim=-1)
        targets = torch.zeros_like(log_probs).scatter_(1, target.unsqueeze(1), 1)
        targets = (1 - self.epsilon) * targets + self.epsilon / n_classes
        
        # 计算基础损失
        loss_per_sample = (-targets * log_probs).sum(dim=-1)
        
        # 应用类别权重（针对不平衡数据集）
        if self.class_weights is not None:
            weights = self.class_weights.to(target.device)
            sample_weights = weights[target]
            loss = (loss_per_sample * sample_weights).mean()
        else:
            loss = loss_per_sample.mean()
        
        return loss


def mixup_data(x, y, alpha=1.0):
    import numpy as np
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def rand_bbox(size, lam):
    import numpy as np
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    return bbx1, bby1, bbx2, bby2


def cutmix_data(x, y, alpha=1.0):
    import numpy as np
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))
    y_a, y_b = y, y[index]
    return x, y_a, y_b, lam


if __name__ == '__main__':
    from utils import count_parameters
    # 测试代码保持基本不变，用于debug
    config = {
        'model': {
            'name': 'convnext_tiny.fb_in22k_ft_in1k',
            'num_classes': 100,
            'pretrained': True,
            'dropout': 0.0,
            'use_attention': True,
            'drop_path_rate': 0.1
        },
        'training': {
            'use_gradient_checkpointing': False
        }
    }
    model = create_model(config)
    print("模型创建成功")
    x = torch.randn(2, 3, 384, 384)
    output = model(x)
    print(f"输出形状: {output.shape}")
