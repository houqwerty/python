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

class EventVOTDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = os.path.join(root_dir, split)
        self.transform = transform
        self.samples = self._load_samples()

    def _load_samples(self):
        samples = []
        for recording_dir in os.listdir(self.root_dir):
            recording_path = os.path.join(self.root_dir, recording_dir)
            if not os.path.isdir(recording_path):
                continue

            gt_file = os.path.join(recording_path, 'groundtruth.txt')
            absent_file = os.path.join(recording_path, 'absent.txt')

            try:
                with open(gt_file, 'r') as f:
                    gt_boxes = [list(map(float, line.strip().split(','))) for line in f]
                with open(absent_file, 'r') as f:
                    absent_flags = [int(line.strip()) for line in f]

                img_dir = os.path.join(recording_path, 'img')
                img_files = sorted(os.listdir(img_dir))

                for idx, img_file in enumerate(img_files):
                    if idx >= len(absent_flags) or absent_flags[idx] == 0:
                        continue

                    img_path = os.path.join(img_dir, img_file)
                    samples.append({
                        'image': img_path,
                        'bbox': gt_boxes[idx],
                        'recording': recording_dir,
                        'frame_idx': idx
                    })
            except Exception as e:
                print(f"Error loading {recording_dir}: {str(e)}")
                continue

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        try:
            # 加载图像并转换为三通道
            image = cv2.imread(sample['image'], cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Failed to read image: {sample['image']}")

            # 转换为三通道模拟RGB
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

            # 获取边界框信息
            bbox = sample['bbox']  # [x1, y1, w, h]
            boxes = [[
                bbox[0],
                bbox[1],
                bbox[0] + bbox[2],
                bbox[1] + bbox[3]
            ]]
            labels = [1]  # 单一目标类别

            # 应用数据增强
            if self.transform:
                transformed = self.transform(
                    image=image,
                    bboxes=boxes,
                    labels=labels
                )
                image = transformed['image']
                boxes = transformed['bboxes']
                labels = transformed['labels']

            # 转换为Tensor
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)

            target = {
                'boxes': boxes,
                'labels': labels
            }

            return image, target

        except Exception as e:
            print(f"Error processing sample {idx}: {str(e)}")
            # 返回空目标作为占位符
            return torch.zeros((3, 256, 256), dtype=torch.float32), {
                'boxes': torch.zeros((0, 4), dtype=torch.float32),
                'labels': torch.zeros(0, dtype=torch.int64)
            }
