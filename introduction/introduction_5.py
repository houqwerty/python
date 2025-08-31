import torch
import torchvision
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import torchvision.transforms as T

# 数据预处理
transform = transforms.Compose([
    transforms.ToTensor(),  # 转换为Tensor类型
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 归一化
])

# 下载并加载 Pascal VOC 数据集
dataset = datasets.VOCDetection(root='./data', year='2012', image_set='train', download=True, transform=transform)

# 数据加载器
dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)

# 使用预训练的 Faster R-CNN 模型
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
model.eval()  # 设置为评估模式

# 读取一张示例图像进行目标检测
image_path = '../data/VOCdevkit/VOC2012/JPEGImages/2008_000003.jpg'  # 替换为你想要检测的图像路径
image = Image.open(image_path)

# 转换为Tensor并执行预测
image_tensor = T.ToTensor()(image).unsqueeze(0)  # 扩展维度，以符合模型输入格式

# 使用模型进行预测
with torch.no_grad():  # 禁用梯度计算，以加速推理
    prediction = model(image_tensor)

# 输出预测结果
boxes = prediction[0]['boxes']  # 边界框
labels = prediction[0]['labels']  # 类别
scores = prediction[0]['scores']  # 置信度

# COCO 类别映射
COCO_CLASSES = [
    "N/A", "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "N/A", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",
    "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A",
    "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A"
]

# 可视化图像和边界框
def plot_results(image, boxes, labels, scores):
    fig, ax = plt.subplots(1, figsize=(12, 9))
    ax.imshow(image)

    for box, label, score in zip(boxes, labels, scores):
        if score > 0.5:  # 只显示置信度高于 0.5 的物体
            xmin, ymin, xmax, ymax = box
            rect = patches.Rectangle(
                (xmin, ymin), xmax - xmin, ymax - ymin,
                linewidth=2, edgecolor='r', facecolor='none'
            )
            ax.add_patch(rect)
            ax.text(xmin, ymin, f'{COCO_CLASSES[label.item()]} {score.item():.2f}', color='yellow', fontsize=12)

    plt.show()

# 获取并可视化预测结果
plot_results(image, boxes, labels, scores)
