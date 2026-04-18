import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np
from tqdm import tqdm
import sys
import argparse
from model import create_model
from utils import load_config

class TestDataset(Dataset):
    def __init__(self, test_dir, transform=None):
        self.test_dir = test_dir
        self.transform = transform
        self.image_files = [f for f in sorted(os.listdir(test_dir)) if f.endswith(('.jpg', '.png', '.jpeg'))]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.test_dir, self.image_files[idx])
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, self.image_files[idx]
        except:
            return None, None

def collate_fn(batch):
    batch = [(img, name) for img, name in batch if img is not None and name is not None]
    if len(batch) == 0:
        return None, None
    images = torch.stack([item[0] for item in batch])
    names = [item[1] for item in batch]
    return images, names

def predict(test_dir='test_dataset',
            model_path='../model/best_model.pth',
            config_path='../model/config.json',
            output_path='../results/submission.csv'):
   
    config = load_config(config_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 强制关闭TTA（保留原逻辑）
    config['inference']['use_tta'] = False
    
    print("Loading Model...")
    model = create_model(config)
    
    # 加载权重 (此时 best_model.pth 中保存的是 EMA 权重)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)  # 兼容新版PyTorch
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded (Val Acc: {checkpoint.get('val_acc', 0):.2f}%)")

    # 标准推理 Transform（完全对齐第一段代码）
    transform = transforms.Compose([
        transforms.Resize(int(config['data']['image_size'] * 1.14)),
        transforms.CenterCrop(config['data']['image_size']),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 验证测试目录是否存在（新增：对齐第一段代码的容错逻辑）
    if not os.path.exists(test_dir):
        raise FileNotFoundError(f"测试目录不存在：{os.path.abspath(test_dir)}")
    
    test_dataset = TestDataset(test_dir, transform=transform)
    # 对齐第一段代码的DataLoader参数（pin_memory=True、非阻塞传输）
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config['inference']['batch_size'], 
        shuffle=False, 
        num_workers=config['data']['num_workers'],
        pin_memory=True,  # 对齐第一段代码
        collate_fn=collate_fn
    )

    predictions = []
    confidences = []
    image_names = []
    
    # 读取标签映射（完全对齐第一段代码）
    labels_df = pd.read_csv(config['data']['labels_path'])
    classes = sorted(labels_df['category_id'].unique())
    idx_to_class = {idx: cls for idx, cls in enumerate(classes)}

    print(f"Starting Inference (Single Model) on {len(test_dataset)} samples...")
    print(f"Using device: {device}")
    
    use_amp = config['system'].get('mixed_precision', False) and torch.cuda.is_available()  # 对齐第一段代码的AMP逻辑
    with torch.no_grad():
        for images, img_files in tqdm(test_loader, desc='预测进度'):
            if images is None:
                continue
            images = images.to(device, non_blocking=True)  # 非阻塞传输（对齐第一段代码）
            # 混合精度推理（对齐第一段代码的AMP开关逻辑）
            if use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
            else:
                outputs = model(images)
            
            probs = F.softmax(outputs, dim=1)
            confs, preds = probs.max(1)
            
            predictions.extend(preds.cpu().numpy())
            confidences.extend(confs.cpu().numpy())
            image_names.extend(img_files)

    # 空预测检查（新增：对齐第一段代码的容错）
    if len(predictions) == 0:
        raise ValueError("未检测到有效图片！请检查测试目录下是否有 .jpg/.png/.jpeg 格式文件")
    
    final_preds = [idx_to_class[p] for p in predictions]
    
    # 确保输出目录存在（对齐第一段代码）
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df = pd.DataFrame({
        'filename': image_names,
        'category_id': final_preds,
        'confidence': confidences
    })
    
    df.to_csv(output_path, index=False, encoding='utf-8')  # 指定编码（对齐第一段代码）
    print(f"\nResults saved to {os.path.abspath(output_path)}")
    
    # 输出统计信息（对齐第一段代码）
    print("\n预测类别分布 (Top 10):")
    print(df['category_id'].value_counts().sort_index().head(10))
    print(f"\n平均置信度: {np.mean(confidences):.4f}")
    print(f"最小置信度: {np.min(confidences):.4f}")
    print(f"最大置信度: {np.max(confidences):.4f}")

    return df

def main():
  
    parser = argparse.ArgumentParser(description='花卉分类预测')
    parser.add_argument('--test_dir', type=str, default='test_dataset',
                        help='测试数据目录（默认：当前目录下的 test_dataset）')
    parser.add_argument('--model_path', type=str, default='../model/best_model.pth',
                        help='模型权重路径')
    parser.add_argument('--config_path', type=str, default='../model/config.json',
                        help='配置文件路径')
    parser.add_argument('--output_path', type=str, default='../results/submission.csv',
                        help='输出文件路径')
    parser.add_argument('--no_tta', action='store_true',
                        help='禁用测试时增强（本代码已强制关闭，仅做参数兼容）')

    # 兼容第一段代码的「简化传参逻辑」（非--开头的参数）
    if len(sys.argv) > 1 and not sys.argv[1].startswith('--'):
        # 传参格式：python script.py [test_dir] [output_path]
        test_dir = sys.argv[1] if len(sys.argv) > 1 else 'test_dataset'
        output_path = sys.argv[2] if len(sys.argv) > 2 else '../results/submission.csv'
        
        predict(
            test_dir=test_dir,
            model_path='../model/best_model.pth',
            config_path='../model/config.json',
            output_path=output_path
        )
    else:
        args = parser.parse_args()
        
        predict(
            test_dir=args.test_dir,
            model_path=args.model_path,
            config_path=args.config_path,
            output_path=args.output_path
        )

if __name__ == '__main__':
    main()