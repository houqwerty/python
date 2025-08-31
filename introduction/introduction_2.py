import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

# 1. 加载California房价数据集
california = fetch_california_housing()
X = california.data  # 特征
y = california.target  # 目标房价

# 2. 数据预处理：特征标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. 拆分数据集：80% 训练，20% 测试
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 4. 转换为 PyTorch Tensor
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)  # 需要将目标转为列向量
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

# 5. 定义多层感知器（MLP）模型
class MLPRegressor(nn.Module):
    def __init__(self, input_size):
        super(MLPRegressor, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)  # 第一层，全连接层
        self.fc2 = nn.Linear(64, 32)          # 第二层
        self.fc3 = nn.Linear(32, 1)           # 输出层，1个输出表示房价

    def forward(self, x):
        x = torch.relu(self.fc1(x))  # ReLU 激活函数
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# 6. 创建模型
input_size = X_train.shape[1]  # 特征的维度（8个特征）
model = MLPRegressor(input_size)
print(model)

# 7. 定义损失函数和优化器
criterion = nn.MSELoss()  # 均方误差损失函数（回归任务）
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 8. 训练模型
num_epochs = 100
train_losses = []  # 用于存储每个 epoch 的训练损失

for epoch in range(num_epochs):
    model.train()

    # 前向传播
    predictions = model(X_train_tensor)  # 输入训练数据
    loss = criterion(predictions, y_train_tensor)  # 计算损失

    # 反向传播
    optimizer.zero_grad()  # 清除之前的梯度
    loss.backward()  # 计算当前梯度
    optimizer.step()  # 更新模型参数

    # 记录每个 epoch 的损失
    train_losses.append(loss.item())

    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

# 绘制训练损失图
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 6))
plt.plot(range(1, num_epochs + 1), train_losses, label='Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss per Epoch')
plt.legend()
plt.show()

# 9. 测试模型
model.eval()  # 切换到评估模式
with torch.no_grad():
    y_pred = model(X_test_tensor)  # 获取预测值

    # 计算均方误差
    mse = mean_squared_error(y_test, y_pred.numpy())
    print(f'Mean Squared Error on Test Set: {mse:.4f}')

    # 可选：计算 R² 得分（决定系数）
    r2_score = 1 - (mse / np.var(y_test))  # 简单计算 R²
    print(f'R² Score on Test Set: {r2_score:.4f}')

    # 预测值 vs 实际值
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred.numpy(), color='blue', label='Predicted vs Actual')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linestyle='--', label='Ideal Prediction')
    plt.xlabel('Actual Prices')
    plt.ylabel('Predicted Prices')
    plt.title('Actual vs Predicted House Prices')
    plt.legend()
    plt.show()
