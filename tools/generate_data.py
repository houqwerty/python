import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import Dataset, DataLoader

import torch
# from torch.utils.data import Dataset, DataLoader
# class MyDataSet(Dataset):
#     def __init__(self, data, labels):
#         self.data = data
#         self.labels = labels
#     def __len__(self):
#         return len(self.data)
#     def __getitem__(self, idx):
#         return self.data[idx], self.labels[idx]
# with open('train.txt', 'w') as f:
#     for i in range(1, 10000):
#         array_ = np.random.randint(low = 0, high= 1000, size = 5)
#         temp = 0
#         for i in array_:
#             temp ^= i
#         array_ =  np.append(array_, temp)
#         f.write(np.array2string(array_, separator=','))
#         f.write('\n')
# with open('test.txt', 'w') as f:
#     for i in range(1, 100):
#         array_ = np.random.randint(low = 0, high= 1000, size = 5)
#         temp = 0
#         for i in array_:
#             temp ^= i
#         array_ =  np.append(array_, temp)
#         f.write(np.array2string(array_, separator=','))
#         f.write('\n')
import torch

datas = []
labels = []
for i in range(10000):
    data = np.random.randint(low = 0, high= 10, size = 2)
    label = 0
    for i in data:
        label ^= i
    datas.append(data)
    labels.append(label)
datas = np.array(datas)
labels = np.array(labels)

torch.save((datas, labels), '../data_labels.pt')

