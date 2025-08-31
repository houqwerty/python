import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch import nn, optim

# 定义数据转换操作（归一化）
transform = transforms.Compose([
    transforms.ToTensor(),  # 将图片转为Tensor格式
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # 归一化到 [-1, 1] 范围
])

# 下载训练集和测试集
train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

# 创建数据加载器
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# 定义卷积神经网络（CNN）
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)  # 输入3通道，输出64通道
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)  # 输入64通道，输出128通道
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)  # 输入128通道，输出256通道

        self.pool = nn.MaxPool2d(2, 2)  # 2x2的最大池化

        self.fc1 = nn.Linear(256 * 4 * 4, 1024)  # 256个通道，特征图大小为4x4
        self.fc2 = nn.Linear(1024, 10)  # 输出10个类别

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))  # 卷积层1 + 激活函数 + 池化层
        x = self.pool(torch.relu(self.conv2(x)))  # 卷积层2 + 激活函数 + 池化层
        x = self.pool(torch.relu(self.conv3(x)))  # 卷积层3 + 激活函数 + 池化层

        x = x.view(-1, 256 * 4 * 4)  # 展平张量

        x = torch.relu(self.fc1(x))  # 全连接层1
        x = self.fc2(x)  # 全连接层2（输出层）
        return x

# 创建模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SimpleCNN().to(device)

# 选择损失函数
criterion = nn.CrossEntropyLoss()

# 初始化优化器，指定学习率
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练过程
num_epochs = 10
for epoch in range(num_epochs):
    model.train()  # 设置模型为训练模式
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)  # 将数据转移到GPU/CPU上
        optimizer.zero_grad()  # 清除上一步的梯度
        outputs = model(images)  # 前向传播
        loss = criterion(outputs, labels)  # 计算损失
        loss.backward()  # 反向传播
        optimizer.step()  # 更新模型参数

        running_loss += loss.item()

        # 计算准确率
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(train_loader)
    epoch_accuracy = 100 * correct / total

    print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.2f}%")

# 测试模型
model.eval()  # 设置模型为评估模式
correct = 0
total = 0

with torch.no_grad():  # 不计算梯度，节省内存
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

test_accuracy = 100 * correct / total
print(f"Test Accuracy: {test_accuracy:.2f}%")
model_path = "../simple_cnn_model.pth"  # 模型保存路径

# 保存模型的 state_dict
torch.save(model.state_dict(), model_path)
print(f"模型已保存到 {model_path}")