import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import cv2
import matplotlib.pyplot as plt
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import torch.optim as optim
import json
import albumentations as A
from albumentations.pytorch import ToTensorV2
import dataset.EventVOTDataset as my_EventVOTDataset

import tools.hhh_save

data_dir = r'E:\projects\python\data\event_camera'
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
        # 确保target是字典类型
        if isinstance(target, dict):
            targets.append(target)
        else:
            print(f"Invalid target type: {type(target)}")
            targets.append({
                'boxes': torch.zeros((0, 4), dtype=torch.float32),
                'labels': torch.zeros(0, dtype=torch.int64)
            })
    return images, targets


# 创建DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=collate_fn
)

test_loader = DataLoader(
    test_dataset,
    batch_size=1,
    shuffle=False,
    collate_fn=collate_fn
)

# 初始化模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 加载预训练模型 (使用官方Faster R-CNN权重)
model = fasterrcnn_resnet50_fpn(pretrained=True)
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)  # 2类（背景+目标）
model = model.to(device)

# 优化器
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练循环
best_loss = float('inf')
for epoch in range(10):
    model.train()
    epoch_loss = 0.0
    for batch_idx, (images, targets) in enumerate(train_loader):
        # 跳过空目标批次
        if all(len(t['boxes']) == 0 for t in targets):
            continue

        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # 前向传播
        loss_dict = model(images, targets)
        # print(loss_dict)
        losses = sum((loss) for loss in loss_dict.values())
        # print(losses)
        # 反向传播
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        epoch_loss += losses.item()

        if batch_idx % 10 == 0:
            print(f'Epoch: {epoch}, Batch: {batch_idx}, Loss: {losses:.4f}')
            tools.hhh_save.save_text_to_file(f'Epoch: {epoch}, Batch: {batch_idx}, Loss: {losses:.4f}',
                                             r'E:\projects\python\text\test_faster_rcnn.txt')

    # 保存最佳模型
    avg_loss = epoch_loss / len(train_loader)
    if avg_loss < best_loss:
        best_loss = avg_loss
        print(f'Saved new best model with loss: {best_loss:.4f}')


# 可视化函数
def visualize_detection(image, pred_bbox, gt_bbox):
    image = image.permute(1, 2, 0).cpu().numpy()
    image = (image * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]) * 255
    image = image.astype('uint8')

    fig, ax = plt.subplots(1)
    ax.imshow(image)

    # 绘制预测框
    if pred_bbox is not None:
        x1, y1, w, h = pred_bbox
        rect = plt.Rectangle(
            (x1, y1), w, h,
            linewidth=2, edgecolor='r', facecolor='none', label='Pred'
        )
        ax.add_patch(rect)

    # 绘制真实框
    if gt_bbox is not None:
        x1, y1, w, h = gt_bbox
        rect = plt.Rectangle(
            (x1, y1), w, h,
            linewidth=2, edgecolor='g', facecolor='none', label='GT'
        )
        ax.add_patch(rect)

    plt.legend()
    plt.show()


# 测试推理
model.eval()
with torch.no_grad():
    for i in range(min(5, len(test_dataset))):  # 测试前5个样本
        image, target = test_dataset[i]
        image_tensor = image.unsqueeze(0).to(device)

        predictions = model(image_tensor)
        pred = predictions[0]

        # 获取预测框
        pred_bbox = None
        if len(pred['boxes']) > 0:
            scores = pred['scores']
            idx = torch.argmax(scores)
            box = pred['boxes'][idx].cpu().numpy()
            # 转换为[x1, y1, w, h]格式
            pred_bbox = [box[0], box[1], box[2] - box[0], box[3] - box[1]]

        # 获取真实框
        gt_bbox = None
        if len(target['boxes']) > 0:
            box = target['boxes'][0].cpu().numpy()
            gt_bbox = [box[0], box[1], box[2] - box[0], box[3] - box[1]]

        # 可视化
        visualize_detection(
            image=torch.from_numpy(image).permute(2, 0, 1),
            pred_bbox=pred_bbox,
            gt_bbox=gt_bbox
        )