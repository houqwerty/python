import torch
import matplotlib.pyplot as plt

class deal_img:
    def __init__(self):
        pass

    def box_corner_to_center(self,boxes):
        """从（左上，右下）转换到（中间，宽度，高度）"""
        x1, y1, x2, y2 = boxes[0], boxes[1], boxes[2], boxes[3]
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        return torch.tensor([cx, cy, w, h])

    def box_center_to_corner(self,boxes):
        """从（中间，宽度，高度）转换到（左上，右下）"""
        cx, cy, w, h = boxes[0], boxes[1], boxes[2], boxes[3]
        x1 = cx - 0.5 * w
        y1 = cy - 0.5 * h
        x2 = cx + 0.5 * w
        y2 = cy + 0.5 * h
        return torch.tensor([x1, y1, x2, y2])

    def bbox_to_rect(self,bbox, color):
        """将边界框(左上x,左上y,右下x,右下y)格式转换成matplotlib格式"""
        return plt.Rectangle(
            xy=(bbox[0], bbox[1]),
            width=bbox[2] - bbox[0],
            height=bbox[3] - bbox[1],
            fill=False,
            edgecolor=color,
            linewidth=2)