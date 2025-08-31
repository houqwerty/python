import numpy as np
import torch

datas = []
labels = []
for i in range(100):
    data = np.random.randint(low = 0, high= 10, size = 2)
    label = 0
    for i in data:
        label ^= i
    datas.append(data)
    labels.append(label)
datas = np.array(datas)
labels = np.array(labels)
torch.save((datas, labels), '../test/test_data_labels.pt')