# 文件名: ball_dataset.py

import os
import torch
import numpy as np
from torch.utils.data import Dataset
import cv2
import re
import torchvision.transforms as T


class ball_dataset(Dataset):
    def __init__(self, root_dir, transforms=None):
        self.root_dir = root_dir
        # MODIFIED: 修正了transform的初始化逻辑，使其更规范
        if transforms is None:
            self.transforms = T.Compose([T.ToTensor()])
        else:
            self.transforms = transforms

        # MODIFIED: _load_samples 现在会返回一个更健壮的样本列表
        self.samples = self._load_samples()

    def __deal_str(self, str_line):
        pattern = r'(\d+):\[(.*)\]'
        match = re.match(pattern.strip(), str_line.strip())
        if match:
            values_str = match.group(2)
            float_values = list(map(float, re.findall(r'[-+]?\d*\.\d+|\d+', values_str)))
            bool_str = re.search(r'False|True', values_str).group()
            boolean_value = True if bool_str == "True" else False
            float_values.append(boolean_value)
            return float_values
        else:
            print(f"标签行无法匹配格式: {str_line}")
            return None

    def _load_samples(self):
        # MODIFIED: 重写了整个加载逻辑，使其更健壮
        print("正在加载和匹配样本...")
        samples = []
        gt_boxes_map = {}
        gt_file = os.path.join(self.root_dir, "label.txt")

        # 1. 读取所有标签，并存入一个以帧号为键的字典
        with open(gt_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                # 从行首解析帧号，例如 '123:[...]' -> 123
                frame_match = re.match(r'(\d+):', line)
                if frame_match:
                    frame_idx = int(frame_match.group(1))
                    label_data = self.__deal_str(line)
                    if label_data:
                        gt_boxes_map[frame_idx] = label_data

        # 2. 遍历图片文件夹
        img_files = sorted(os.listdir(self.root_dir))
        for img_file in img_files:
            if not img_file.endswith(".png"):
                continue

            # 3. 从图片文件名中解析帧号，例如 'frame_0123.png' -> 123
            frame_match = re.search(r'(\d+)', img_file)
            if not frame_match:
                continue
            frame_idx = int(frame_match.group(0))

            # 4. 如果该帧号在标签字典中存在，则认为是一个有效的样本
            if frame_idx in gt_boxes_map:
                img_path = os.path.join(self.root_dir, img_file)
                samples.append({
                    'image': img_path,
                    'label': gt_boxes_map[frame_idx],
                    'idx': frame_idx
                })
        print(f"加载完成！共找到 {len(samples)} 个有效样本。")
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # MODIFIED: 重写了 __getitem__ 的核心逻辑，以确保输出格式正确
        sample = self.samples[idx]

        image = cv2.imread(sample['image'], cv2.IMREAD_GRAYSCALE)
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        label_data = sample['label']
        center_x, center_y, radius, is_visible = label_data

        boxes = []
        labels = []

        # 核心逻辑：只有当物体可见且边界框有效时，才创建数据
        if is_visible:
            x_min = center_x - radius
            y_min = center_y - radius
            x_max = center_x + radius
            y_max = center_y + radius

            # 增加健壮性检查，确保边界框宽高为正
            if x_max > x_min and y_max > y_min:
                boxes.append([x_min, y_min, x_max, y_max])
                # 标签必须是整数类别，这里我们用 1 代表“球”
                labels.append(1)

        # 转换为Tensor，即使没有物体，也要返回正确形状的空Tensor
        # boxes 形状: [N, 4], N是物体数量
        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        # labels 形状: [N], N是物体数量
        labels = torch.as_tensor(labels, dtype=torch.int64)

        target = {}
        target["boxes"] = boxes
        target["labels"] = labels

        if self.transforms:
            image = self.transforms(image)

        return image, target