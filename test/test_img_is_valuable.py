import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import cv2
import matplotlib.pyplot as plt
import torch
from d2l import torch as d2l
import tools.box_ops as box_ops
path = r'E:\projects\python\data\event_camera\test\recording_2022-10-10_17-31-39\img\0000.png'
boxes = [403.1687,163.7091,147.8678,131.6376]
d2l.set_figsize()
img = d2l.plt.imread(path)
d2l.plt.imshow(img)
fig = d2l.plt.imshow(img)
def bbox_to_rect(bbox, color):
    # 将边界框(左上x,左上y,右下x,右下y)格式转换成matplotlib格式：
    # ((左上x,左上y),宽,高)
    return d2l.plt.Rectangle(
        xy=(bbox[0], bbox[1]), width=bbox[2], height=bbox[3],
        fill=False, edgecolor=color, linewidth=2)
print(boxes)
print(box_ops.clip_box(boxes,1280,720))
fig.axes.add_patch(bbox_to_rect(boxes, 'green'))
plt.show()