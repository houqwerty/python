import torch
from torch.utils.data import Dataset, DataLoader
class MyDataset(Dataset):
    def __init__(self, datas, labels):
        self.datas = torch.tensor(datas, dtype=torch.float32)  # 将数据转换为 Tensor
        self.labels = torch.tensor(labels, dtype=torch.float32)  # 将标签转换为 Tensor
    def __len__(self):
        """返回数据集的大小"""
        return len(self.datas)

    def __getitem__(self, idx):
        """获取一个样本"""
        return self.datas[idx], self.labels[idx]