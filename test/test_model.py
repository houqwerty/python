import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchmetrics.detection.mean_ap import MeanAveragePrecision

# 确保你的 ball_dataset.py 文件可以被导入
import dataset.ball_dataset as ball_dataset

# --- 1. 数据准备 ---
data_dir = r'E:\projects\python\data\test_50ms_5000'
dataset = ball_dataset.ball_dataset(data_dir)

# 检查数据集是否为空
if len(dataset) == 0:
    raise ValueError("数据集加载失败，没有找到任何有效样本，请检查路径和标签文件！")

train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
generator = torch.Generator().manual_seed(42)
train_dataset, test_dataset = random_split(dataset, [train_size, test_size], generator=generator)


def collate_fn(batch):
    return tuple(zip(*batch))


# MODIFIED: 减小了 batch_size，32对于目标检测模型来说太大了，很容易导致显存溢出
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)

# --- 2. 模型和优化器 ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"将使用设备: {device}")

# MODIFIED: 使用新的 `weights` 参数加载预训练模型，`pretrained` 已被弃用
model = fasterrcnn_resnet50_fpn(weights='DEFAULT')
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)  # 2类（背景+目标"球"）
model.to(device)

optimizer = optim.Adam(model.parameters(), lr=0.001)

# --- 3. 训练循环 ---
print("开始训练...")
num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0.0
    for batch_idx, (images, targets) in enumerate(train_loader):
        images = list(image.to(device) for image in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        epoch_loss += losses.item()

        if (batch_idx + 1) % 10 == 0:
            print(
                f'Epoch [{epoch + 1}/{num_epochs}], Batch [{batch_idx + 1}/{len(train_loader)}], Loss: {losses.item():.4f}')

    print(f"--- Epoch {epoch + 1} 完成, 平均 Loss: {epoch_loss / len(train_loader):.4f} ---")

# --- 4. 测试推理 ---
print("\n开始在测试集上进行评估...")
model.eval()
metric = MeanAveragePrecision()

with torch.no_grad():
    for images, targets in test_loader:
        images = list(img.to(device) for img in images)

        outputs = model(images)
        # 将模型的输出移到CPU以匹配targets，因为torchmetrics通常在CPU上聚合结果
        outputs = [{k: v.to('cpu') for k, v in t.items()} for t in outputs]

        metric.update(outputs, targets)

# 计算并打印最终的mAP结果
print("\n评估完成。正在计算最终指标...")
results = metric.compute()
print("\n--- mAP 评估结果 ---")
for k, v in results.items():
    if isinstance(v, torch.Tensor):
        print(f"{k}: {v.item():.4f}")

print("----------------------")