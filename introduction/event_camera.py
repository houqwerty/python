import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import cv2
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2
import tools.hhh_logging as my_logging
import logging
import tools.hhh_date as my_date
import tools.hhh_path as my_path
now = my_date.get_current_time("%Y-%m-%d")
logging_path = f"../text_logging/event_camera/{now}_logging.txt"
my_path.ensure_file_return_dir(logging_path)
logger = my_logging.Logger(
        log_file=logging_path,
        console_level=logging.DEBUG,
        file_level=logging.DEBUG,
        console_format="[%(levelname)s] >> %(message)s",
        file_format="%(asctime)s | %(name)-15s | %(levelname)-8s | %(message)s"
    )
app_logger = logger.get_logger("MAIN")

data_dir = '../data/event_camera'


import dataset.EventVOTDataset as my_EventVOTDataset

# 创建数据增强变换
transform = A.Compose([
    A.Resize(256, 256),
    A.HorizontalFlip(p=0.5),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))
# 初始化数据集
train_dataset = my_EventVOTDataset.EventVOTDataset(root_dir=data_dir, split='train', transform=transform)
test_dataset = my_EventVOTDataset.EventVOTDataset(root_dir=data_dir, split='test', transform=transform)
# 自定义collate_fn处理空目标
def collate_fn(batch):
    images = []
    targets = []
    for image, target in batch:
        images.append(image)
        # 提前处理目标数据格式
        if isinstance(target, dict):
            target['boxes'] = target.get('boxes', torch.zeros((0, 4), dtype=torch.float32))
            target['labels'] = target.get('labels', torch.zeros(0, dtype=torch.int64))
        else:
            target = {
                'boxes': torch.zeros((0, 4), dtype=torch.float32),
                'labels': torch.zeros(0, dtype=torch.int64)
            }
        targets.append(target)

    # 一次性迁移所有数据到GPU [4,5](@ref)
    images = torch.stack(images).to(device)  # [batch, C, H, W]

    # 迁移目标数据到GPU
    gpu_targets = []
    for t in targets:
        gpu_targets.append({
            'boxes': t['boxes'].to(device),
            'labels': t['labels'].to(device)
        })
    return images, gpu_targets
# 创建DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    collate_fn=collate_fn
)

test_loader = DataLoader(
    test_dataset,
    batch_size=1,
    shuffle=False,
    collate_fn=collate_fn
)

import torch.nn as nn


class BasicConv2d(nn.Module):
    """基础卷积块：卷积 + BN + ReLU"""

    def __init__(self, in_channels, out_channels, **kwargs):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Inception(nn.Module):
    """Inception 模块：多尺度特征并行提取"""

    def __init__(self, in_channels, ch1x1, ch3x3red, ch3x3, ch5x5red, ch5x5, pool_proj):
        super().__init__()
        # 分支1：1x1卷积
        self.branch1 = BasicConv2d(in_channels, ch1x1, kernel_size=1)

        # 分支2：1x1降维 + 3x3卷积
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channels, ch3x3red, kernel_size=1),
            BasicConv2d(ch3x3red, ch3x3, kernel_size=3, padding=1)
        )

        # 分支3：1x1降维 + 5x5卷积
        self.branch3 = nn.Sequential(
            BasicConv2d(in_channels, ch5x5red, kernel_size=1),
            BasicConv2d(ch5x5red, ch5x5, kernel_size=5, padding=2)
        )

        # 分支4：3x3池化 + 1x1卷积
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            BasicConv2d(in_channels, pool_proj, kernel_size=1)
        )

    def forward(self, x):
        outputs = [
            self.branch1(x),
            self.branch2(x),
            self.branch3(x),
            self.branch4(x)
        ]
        return torch.cat(outputs, 1)  # 通道维度拼接
class EventYOLO(nn.Module):
    """目标检测版 GoogLeNet：含 Inception 模块 + 检测头"""

    def __init__(self, num_classes=1):  # 默认单目标检测
        super().__init__()
        # 初始卷积层
        self.conv1 = nn.Sequential(
            BasicConv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        # Inception 模块堆叠（简化版）
        self.inception3a = Inception(64, 32, 48, 64, 8, 16, 16)
        self.inception3b = Inception(128, 64, 64, 96, 16, 48, 32)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 目标检测头
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局平均池化
            nn.Flatten(),
            nn.Linear(240, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 4)
        )

    def forward(self, x):
        x = self.conv1(x)  # [b, 64, 56, 56]
        x = self.inception3a(x)  # [b, 128, 56, 56]
        x = self.maxpool(x)  # [b, 128, 28, 28]
        x = self.inception3b(x)  # [b, 192, 28, 28]
        x = self.head(x)  # [b, 4]
        return x
import torch.nn.functional as F  # 标准导入方式

def compute_loss(predictions, targets):
    """
    处理目标检测的特殊损失计算
    支持不同样本有不同数量的边界框
    """
    total_loss = 0
    b = 0
    for i, (pred, target) in enumerate(zip(predictions, targets)):
        if len(target['boxes']) > 0:
            # 计算预测框与真实框的损失
            if b == 0:
                b = 1
            box_loss = F.smooth_l1_loss(pred[:4], target['boxes'][0])
            # 添加分类损失等...
            total_loss += box_loss

    return total_loss / len(predictions)
model = EventYOLO()
app_logger.info(model)
import torch.optim as optim

# 超参数
lr = 0.001
epochs = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 初始化
model = EventYOLO().to(device)
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.optim.lr_scheduler import CosineAnnealingLR

optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
scheduler = CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-6)  # 每50个epoch完成一个完整周期



criterion = nn.SmoothL1Loss()
import tools.hhh_save
# 训练循环

best_loss = 10000.0
for epoch in range(epochs):
    model.train()
    for batch_idx, (images, targets) in enumerate(train_loader):
        images = images.to(device)
        # 目标数据需逐个转移

        # 前向传播
        outputs = model(images)
        loss = compute_loss(outputs, targets)
        if best_loss > loss:
            tools.hhh_save.save_checkpoint(model=model, optimizer=optimizer, current_epoch=batch_idx,
                                       current_loss = loss,checkpoint_dir = "../saved_models", model_name = 'eventvot')
            best_loss = loss

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if batch_idx % 10 == 0:
            app_logger.info(f'Epoch: {epoch}, Batch: {batch_idx}, Loss: {loss.item():.4f}')


def visualize_detection(image, pred_bbox, gt_bbox):
    """绘制预测框和真实框"""
    image = image.squeeze().cpu().numpy()
    pred_bbox = pred_bbox.detach().cpu().numpy()
    gt_bbox = gt_bbox.cpu().numpy()

    plt.imshow(image, cmap='gray')
    plt.gca().add_patch(plt.Rectangle(
        (pred_bbox[0], pred_bbox[1]), pred_bbox[2], pred_bbox[3],
        linewidth=2, edgecolor='r', facecolor='none', label='Pred'
    ))
    plt.gca().add_patch(plt.Rectangle(
        (gt_bbox[0], gt_bbox[1]), gt_bbox[2], gt_bbox[3],
        linewidth=2, edgecolor='g', facecolor='none', label='GT'
    ))
    plt.legend()
    plt.show()
