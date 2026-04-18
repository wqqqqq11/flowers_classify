import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image, ImageFile, UnidentifiedImageError
import pandas as pd
import numpy as np
from tqdm import tqdm
import time
from copy import deepcopy
from sklearn.model_selection import train_test_split

from model import create_model, LabelSmoothingCrossEntropy, mixup_data, cutmix_data, mixup_criterion
from utils import (set_seed, load_config, save_config, AverageMeter,
                   MetricsTracker, save_checkpoint, count_parameters,
                   plot_confusion_matrix, calculate_metrics, save_metrics_report)


class ModelEma(nn.Module):
    """Model Exponential Moving Average V2
    在训练过程中维护模型权重的移动平均值，提升单模型泛化能力
    """
    def __init__(self, model, decay=0.9999, device=None):
        super(ModelEma, self).__init__()
        self.module = deepcopy(model)
        self.module.eval()
        self.decay = decay
        self.device = device
        if self.device is not None:
            self.module.to(device=device)

    def _update(self, model, update_fn):
        with torch.no_grad():
            for ema_v, model_v in zip(self.module.state_dict().values(), model.state_dict().values()):
                if self.device is not None:
                    model_v = model_v.to(device=self.device)
                ema_v.copy_(update_fn(ema_v, model_v))

    def update(self, model):
        self._update(model, update_fn=lambda e, m: self.decay * e + (1. - self.decay) * m)

    def set(self, model):
        self._update(model, update_fn=lambda e, m: m)


class RandAugment:
    def __init__(self, n, m):
        self.n = n
        self.m = m
        # 针对花卉数据集优化：保留更多颜色和形态细节
        intensity = m / 12.0  # 进一步降低强度，花卉分类需要精细特征
        self.augment_list = [
            (transforms.RandomRotation(int(12 * intensity)), 0.4),  # 降低旋转角度和概率
            (transforms.RandomAffine(degrees=0, translate=(0.04 * intensity, 0.04 * intensity)), 0.35),
            # 花卉颜色是关键特征，降低颜色扰动
            (transforms.ColorJitter(brightness=0.08 * intensity, contrast=0.08 * intensity,
                                    saturation=0.08 * intensity, hue=0.03 * intensity), 0.5),
            (transforms.RandomAdjustSharpness(sharpness_factor=1.5, p=1.0), 0.25),  # 降低锐化强度
            (transforms.RandomAutocontrast(p=1.0), 0.25),
            (transforms.RandomEqualize(p=1.0), 0.2),  # 降低均衡化概率
        ]

    def __call__(self, img):
        ops = np.random.choice(len(self.augment_list), self.n, replace=False)
        for op_idx in ops:
            transform, prob = self.augment_list[op_idx]
            if np.random.random() < prob:
                img = transform(img)
        return img


class FlowerDataset(Dataset):
    def __init__(self, data_dir, labels_df, transform=None):
        self.data_dir = data_dir
        self.labels_df = labels_df
        self.transform = transform
        self.classes = sorted(labels_df['category_id'].unique())
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

    def __len__(self):
        return len(self.labels_df)

    def __getitem__(self, idx):
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        attempts = 0
        while attempts < 3:
            row = self.labels_df.iloc[idx]
            img_path = os.path.join(self.data_dir, row['filename'])
            label = self.class_to_idx[row['category_id']]
            try:
                image = Image.open(img_path).convert('RGB')
                if self.transform:
                    image = self.transform(image)
                return image, label
            except Exception:
                attempts += 1
                idx = np.random.randint(0, len(self.labels_df))
                continue
        raise RuntimeError("Failed to load image")


def get_transforms(config, is_training=True):
    image_size = config['data']['image_size']
    if is_training:
        transform_list = [
            # 花卉数据集优化：保留更完整的花朵结构
            transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),  # 缩小比例变化范围
            transforms.RandomHorizontalFlip(p=0.5),
        ]
        if config['augmentation'].get('use_randaugment', False):
            transform_list.append(RandAugment(
                n=config['augmentation'].get('randaugment_n', 2),
                m=config['augmentation'].get('randaugment_m', 6)
            ))
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.08, scale=(0.02, 0.08), ratio=(0.5, 2.0)),  # 更保守的遮挡策略
        ])
        transform = transforms.Compose(transform_list)
    else:
        transform = transforms.Compose([
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    return transform


def train_one_epoch(model, train_loader, criterion, optimizer, device, config, epoch,
                    scaler=None, accumulation_steps=1, model_ema=None):
    model.train()
    losses = AverageMeter()
    accuracies = AverageMeter()
    pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')
    optimizer.zero_grad()

    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        batch_size = images.size(0)

        # 动态调整 Mixup/Cutmix 概率 (最后20个epoch关闭增强以微调)
        current_mixup_prob = config['training']['mixup_prob']
        if epoch > config['training']['num_epochs'] - 20:
            current_mixup_prob = 0.0

        r = np.random.rand()
        use_mix_cut = False

        if r < current_mixup_prob:
            use_mix_cut = True
            if np.random.rand() < 0.5:
                images, labels_a, labels_b, lam = mixup_data(images, labels, config['training']['mixup_alpha'])
            else:
                images, labels_a, labels_b, lam = cutmix_data(images, labels, config['training']['cutmix_alpha'])

        if scaler is not None:
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                if use_mix_cut:
                    loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                else:
                    loss = criterion(outputs, labels)
                loss = loss / accumulation_steps
            scaler.scale(loss).backward()
            if (batch_idx + 1) % accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                if model_ema is not None:
                    model_ema.update(model)
        else:
            outputs = model(images)
            if use_mix_cut:
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
                loss = criterion(outputs, labels)
            loss = loss / accumulation_steps
            loss.backward()
            if (batch_idx + 1) % accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                if model_ema is not None:
                    model_ema.update(model)

        with torch.no_grad():
            _, preds = outputs.max(1)
            # Mixup状态下计算准确率不准确，但保留用于监控
            if not use_mix_cut:
                correct = preds.eq(labels).sum().item()
                acc = 100. * correct / batch_size
            else:
                acc = accuracies.avg # 保持上一个值

        losses.update(loss.item() * accumulation_steps, batch_size)
        accuracies.update(acc, batch_size)
        pbar.set_postfix({'loss': f'{losses.avg:.4f}', 'acc': f'{accuracies.avg:.2f}%'})

    return losses.avg, accuracies.avg


def validate(model, val_loader, criterion, device, epoch, scaler=None):
    model.eval()
    losses = AverageMeter()
    accuracies = AverageMeter()
    all_preds = []
    all_labels = []
    pbar = tqdm(val_loader, desc=f'Epoch {epoch} [Val]')

    with torch.no_grad():
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch_size = images.size(0)

            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

            _, preds = outputs.max(1)
            correct = preds.eq(labels).sum().item()
            acc = 100. * correct / batch_size

            losses.update(loss.item(), batch_size)
            accuracies.update(acc, batch_size)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            pbar.set_postfix({'loss': f'{losses.avg:.4f}', 'acc': f'{accuracies.avg:.2f}%'})

    return losses.avg, accuracies.avg, all_preds, all_labels


def train():
    config = load_config('../model/config.json')
    set_seed(config['system']['seed'])
    device = torch.device(config['system']['device'])
    
    # 强制重新创建目录以防残留
    os.makedirs('../model', exist_ok=True)
    os.makedirs('../results', exist_ok=True)

    labels_df = pd.read_csv(config['data']['labels_path'])
    train_df, val_df = train_test_split(
        labels_df, test_size=config['data']['val_split'],
        stratify=labels_df['category_id'], random_state=config['system']['seed']
    )

    train_dataset = FlowerDataset(config['data']['train_path'], train_df.reset_index(drop=True), get_transforms(config, True))
    val_dataset = FlowerDataset(config['data']['train_path'], val_df.reset_index(drop=True), get_transforms(config, False))

    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'], shuffle=True,
                              num_workers=config['data']['num_workers'], pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=config['training']['batch_size'], shuffle=False,
                            num_workers=config['data']['num_workers'], pin_memory=True)

    # ===== 计算类别权重（针对不平衡数据集） =====
    class_weights = None
    if config['training'].get('use_class_weights', True):
        # 统计训练集中每个类别的样本数
        class_counts = train_df['category_id'].value_counts().sort_index()
        classes = sorted(train_df['category_id'].unique())
        counts = np.array([class_counts[c] for c in classes], dtype=np.float32)
        
        # 使用 effective number of samples 方法计算权重
        # 参考: Class-Balanced Loss Based on Effective Number of Samples
        beta = config['training'].get('class_weight_beta', 0.999)
        effective_num = 1.0 - np.power(beta, counts)
        weights = (1.0 - beta) / effective_num
        weights = weights / weights.sum() * len(classes)  # 归一化使权重均值为1
        
        class_weights = torch.FloatTensor(weights)
        print(f"✓ 类别权重已启用 (beta={beta})")
        print(f"  权重范围: [{weights.min():.3f}, {weights.max():.3f}]")
        print(f"  最大/最小权重比: {weights.max()/weights.min():.2f}")

    model = create_model(config).to(device)
    
    # 初始化 Model EMA
    model_ema = None
    if config['training'].get('use_ema', True):
        print("✓ Model EMA Enabled")
        model_ema = ModelEma(model, decay=config['training'].get('ema_decay', 0.9999), device=device)

    criterion = LabelSmoothingCrossEntropy(
        epsilon=config['training']['label_smoothing'],
        class_weights=class_weights
    )
    
    optimizer = optim.AdamW(model.parameters(), 
                           lr=config['training']['learning_rate'], 
                           weight_decay=config['training']['weight_decay'])

    scaler = torch.amp.GradScaler('cuda') if config['system']['mixed_precision'] else None
    metrics_tracker = MetricsTracker(csv_path='../results/training_log.csv')
    
    best_val_acc = 0.0
    patience_counter = 0
    early_stopping_patience = config['training'].get('early_stopping_patience', 30)

    print("开始训练... Target: >98%")
    for epoch in range(1, config['training']['num_epochs'] + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, config, epoch,
            scaler=scaler, model_ema=model_ema
        )

        # 验证时优先使用 EMA 模型
        val_model = model_ema.module if model_ema is not None else model
        val_loss, val_acc, val_preds, val_labels = validate(val_model, val_loader, criterion, device, epoch, scaler)

        metrics_tracker.update(epoch=epoch, train_loss=train_loss, val_loss=val_loss, 
                               train_acc=train_acc, val_acc=val_acc, lr=config['training']['learning_rate'])

        print(f"Val Acc (EMA): {val_acc:.2f}%")

        # 保存模型：当验证准确率 >= 最佳准确率时保存（相同准确率时保存后面的模型）
        if val_acc >= best_val_acc:
            is_improved = val_acc > best_val_acc  # 判断是否真正提升（在更新前判断）
            best_val_acc = val_acc
            # 保存 EMA 模型权重作为最佳模型
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': val_model.state_dict(), # 保存 EMA 权重
                'val_acc': val_acc,
                'config': config
            }
            save_checkpoint(checkpoint, '../model/best_model.pth')
            if is_improved:
                patience_counter = 0  # 只有真正提升时才重置早停计数器
                print(f"✓ Saved Best Model (Acc: {val_acc:.2f}%) - Improved")
            else:
                print(f"✓ Saved Best Model (Acc: {val_acc:.2f}%) - Equal, keeping later epoch")
        else:
            patience_counter += 1
            print(f"  No improvement for {patience_counter}/{early_stopping_patience} epochs")

        # 早停检查
        if patience_counter >= early_stopping_patience:
            print(f"最佳验证准确率: {best_val_acc:.2f}%")
            break

    print(f"\nFinal Best Accuracy: {best_val_acc:.2f}%")
    save_metrics_report({'best_val_acc': best_val_acc}, '../results/final_report.txt')

if __name__ == '__main__':
    train()
