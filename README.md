# 基于迁移学习的花卉分类微调

基于 ConvNeXt 预训练模型的 152 类花卉细粒度图像分类系统，采用多尺度特征融合与模型集成策略，在小样本场景下实现高精度识别。

## 技术栈

- **深度学习框架**: PyTorch
- **预训练模型库**: timm
- **数据处理**: Pillow, NumPy, Pandas
- **训练优化**: Mixup/Cutmix, RandAugment, Model EMA, Label Smoothing
- **可视化**: matplotlib, seaborn
- **其他工具**: tqdm, scikit-learn

## 项目结构

```
flowers_classify/
├── code/
│   ├── model.py          # 模型架构定义（GeM池化、ECA注意力、多头分类器）
│   ├── train.py          # 训练脚本（含数据增强、EMA、混合精度）
│   ├── predict.py        # 推理预测脚本
│   ├── utils.py          # 工具函数（可视化、指标计算、模型保存）
│   └── requirements.txt  # 依赖包
├── model/
│   ├── config.json       # 训练配置（超参数、路径设置）
│   └── best_model.pth    # 最佳模型权重
├── datasets/
│   ├── train/            # 训练图像
│   └── train_labels.csv  # 标注文件
├── 训练日志/
│   └── training_log.csv  # 训练过程记录
└── results/              # 输出结果（混淆矩阵、预测可视化）
```

## 模型架构

### 核心设计

1. **预训练主干**: ConvNeXt-base (ImageNet-22K 预训练)
2. **多尺度特征融合**: 提取 backbone 4个层级特征进行融合
3. **GeM 可学习池化**: 自适应介于平均池化和最大池化之间
4. **ECA 通道注意力**: 高效通道注意力机制增强特征表达
5. **内部集成**: 3路并行分类器 + 平均融合，提升模型稳定性

## 训练策略

| 策略 | 说明 |
|------|------|
| **RandAugment** | 针对花卉特点优化的自动数据增强 |
| **Mixup/Cutmix** | 数据混合增强，提升泛化能力 |
| **Label Smoothing** | 标签平滑，防止过拟合 |
| **Model EMA** | 指数移动平均，提升单模型性能 |
| **类别权重** | 处理类别不平衡问题 |
| **混合精度训练** | 加速训练、节省显存 |
| **早停机制** | 防止过拟合 |

## 快速开始

### 环境安装

```bash
pip install -r requirements.txt
```

### 数据准备

将训练图像放入 `datasets/train/`，标注文件命名为 `datasets/train_labels.csv`，格式如下：

```csv
filename,category_id,chinese_name,english_name
img_000001.jpg,1,玫瑰,Rosa rugosa
...
```

### 配置修改

编辑 `model/config.json` 调整超参数：

```json
{
    "model": {
        "name": "convnext_base.fb_in22k_ft_in1k",
        "num_classes": 152,
        "pretrained": true
    },
    "training": {
        "batch_size": 32,
        "num_epochs": 200,
        "learning_rate": 0.0001
    }
}
```

### 开始训练

```bash
cd code
python train.py
```

### 推理预测

```bash
cd code
python predict.py --test_dir ../test_dataset --output_path ../results/submission.csv
```

## 项目亮点

1. **迁移学习范式**: 基于 ImageNet-22K 预训练权重，小样本场景快速收敛
2. **模型架构创新**: GeM池化 + ECA注意力 + 多尺度融合 + 内部集成
3. **训练策略完善**: 集成8种高级训练技巧，有效应对数据不平衡
4. **工程实践完整**: 配置驱动、日志监控、早停机制、可视化输出
5. **高性能表现**: 6个epoch达到96.7%，最终97.5%+

## 许可证

MIT License
