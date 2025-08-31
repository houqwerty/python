import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from learning.SimpleModel import SimpleModel
from MyDataset import MyDataset

model = SimpleModel()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)  # 使用随机梯度下降优化器
# 读取保存的数据
datas, labels = torch.load('data_labels.pt')
test_datas, test_labels = torch.load('test/test_data_labels.pt')
datas = torch.tensor(datas, dtype=torch.float32)
labels = torch.tensor(labels, dtype=torch.float32)
test_datas = torch.tensor(test_datas, dtype=torch.float32)
test_labels = torch.tensor(test_labels, dtype=torch.float32)
labels = labels.view(-1, 1)
test_labels = test_labels.view(-1, 1)
mean = datas.mean(dim=0)  # 沿着列（特征）计算均值
std = datas.std(dim=0)    # 沿着列（特征）计算标准差
datas = (datas - mean) / std
test_datas = (test_datas - mean) / std
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min')  # 动态学习率

# 创建数据集实例
dataset = MyDataset(datas, labels)
loader = DataLoader(dataset, batch_size=32, shuffle=True)
num_epochs = 200
for epoch in range(num_epochs):
    model.train()  # 设置模型为训练模式
    total_loss = 0
    for inputs, labels in loader:
        l = criterion(model(inputs), labels)
        optimizer.zero_grad()
        l.backward()
        optimizer.step()
        # print(model(inputs), labels)
    print(model(test_datas)[0], test_labels[0])
    l = criterion(model(test_datas), test_labels)
    # 验证集评估
    model.eval()
    with torch.no_grad():
        val_pred = model(test_datas)
        val_loss = criterion(val_pred, test_labels)
    scheduler.step(val_loss)  # 动态调整学习率
    # 输出每个 epoch 的损失
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {l:.8f}")
