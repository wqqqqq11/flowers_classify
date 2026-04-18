import random
import numpy as np
import torch
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
import csv


def set_seed(seed=42):
    """设置全局随机种子以确保结果可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"随机种子已设置为: {seed}")


def load_config(config_path='../model/config.json'):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    return config


def save_config(config, save_path='../model/config.json'):
    """保存配置文件"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)


class AverageMeter:
    """计算并存储平均值和当前值"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class MetricsTracker:
    """训练指标追踪器 - 支持CSV日志"""

    def __init__(self, csv_path='../results/training_log.csv'):
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        self.learning_rates = []
        self.csv_path = csv_path
        
        # 初始化CSV文件
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'learning_rate'])

    def update(self, epoch=None, train_loss=None, val_loss=None, train_acc=None, val_acc=None, lr=None):
        if train_loss is not None:
            self.train_losses.append(train_loss)
        if val_loss is not None:
            self.val_losses.append(val_loss)
        if train_acc is not None:
            self.train_accs.append(train_acc)
        if val_acc is not None:
            self.val_accs.append(val_acc)
        if lr is not None:
            self.learning_rates.append(lr)
        
        # 写入CSV
        if epoch is not None:
            with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch,
                    f"{train_loss:.6f}" if train_loss is not None else "",
                    f"{train_acc:.4f}" if train_acc is not None else "",
                    f"{val_loss:.6f}" if val_loss is not None else "",
                    f"{val_acc:.4f}" if val_acc is not None else "",
                    f"{lr:.8f}" if lr is not None else ""
                ])

    def plot_metrics(self, save_path='../results/training_metrics.png'):
        """绘制训练指标"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Loss曲线
        axes[0, 0].plot(self.train_losses, label='Train Loss', linewidth=2)
        axes[0, 0].plot(self.val_losses, label='Val Loss', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Accuracy曲线
        axes[0, 1].plot(self.train_accs, label='Train Acc', linewidth=2)
        axes[0, 1].plot(self.val_accs, label='Val Acc', linewidth=2)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].set_title('Training and Validation Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 学习率曲线
        axes[1, 0].plot(self.learning_rates, linewidth=2, color='orange')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].grid(True, alpha=0.3)

        # 最佳性能总结
        best_val_acc = max(self.val_accs) if self.val_accs else 0
        best_epoch = self.val_accs.index(best_val_acc) + 1 if self.val_accs else 0

        summary_text = f"""
        Training Summary:

        Best Val Accuracy: {best_val_acc:.2f}%
        Best Epoch: {best_epoch}

        Final Train Acc: {self.train_accs[-1]:.2f}%
        Final Val Acc: {self.val_accs[-1]:.2f}%

        Final Train Loss: {self.train_losses[-1]:.4f}
        Final Val Loss: {self.val_losses[-1]:.4f}
        """

        axes[1, 1].text(0.1, 0.5, summary_text, fontsize=12,
                        verticalalignment='center', fontfamily='monospace')
        axes[1, 1].axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"训练指标图已保存至: {save_path}")
        plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names=None, save_path='../results/confusion_matrix.png'):
    """绘制混淆矩阵"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)

    # 对于100类，绘制完整混淆矩阵会很大，我们可以绘制归一化版本
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(20, 18))
    sns.heatmap(cm_normalized, annot=False, fmt='.2f', cmap='Blues',
                cbar_kws={'label': 'Normalized Count'})
    plt.title('Confusion Matrix (Normalized)', fontsize=16)
    plt.ylabel('True Label', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"混淆矩阵已保存至: {save_path}")
    plt.close()


def calculate_metrics(y_true, y_pred, class_names=None):
    """计算详细的评估指标"""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    metrics = {
        'accuracy': accuracy_score(y_true, y_pred) * 100,
        'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0) * 100,
        'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0) * 100,
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0) * 100,
        'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0) * 100,
        'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0) * 100,
        'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0) * 100
    }

    return metrics


def save_metrics_report(metrics, save_path='../results/metrics_report.txt'):
    """保存指标报告"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("=" * 50 + "\n")
        f.write("模型评估指标报告\n")
        f.write("=" * 50 + "\n\n")

        for key, value in metrics.items():
            f.write(f"{key:25s}: {value:.4f}%\n")

        f.write("\n" + "=" * 50 + "\n")

    print(f"指标报告已保存至: {save_path}")


def visualize_predictions(images, true_labels, pred_labels, class_names,
                          num_samples=16, save_path='../results/predictions_visualization.png'):
    """可视化预测结果"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    num_samples = min(num_samples, len(images))
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    axes = axes.ravel()

    for idx in range(num_samples):
        img = images[idx]
        true_label = true_labels[idx]
        pred_label = pred_labels[idx]

        # 转换图像用于显示
        if isinstance(img, torch.Tensor):
            img = img.cpu().numpy()

        # 如果是CHW格式，转换为HWC
        if img.shape[0] == 3:
            img = np.transpose(img, (1, 2, 0))

        # 归一化到[0, 1]
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)

        axes[idx].imshow(img)

        color = 'green' if true_label == pred_label else 'red'
        title = f"True: {class_names[true_label] if class_names else true_label}\n"
        title += f"Pred: {class_names[pred_label] if class_names else pred_label}"

        axes[idx].set_title(title, color=color, fontsize=10)
        axes[idx].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"预测可视化已保存至: {save_path}")
    plt.close()


def save_checkpoint(state, save_path='../model/best_model.pth'):
    """保存模型检查点"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(state, save_path)
    print(f"模型已保存至: {save_path}")


def load_checkpoint(model, checkpoint_path, device='cuda'):
    """加载模型检查点"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    return checkpoint


def count_parameters(model):
    """统计模型参数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"参数量: {total_params / 1e6:.2f}M")

    return total_params, trainable_params