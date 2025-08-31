import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score

# 数据转换：将图像转换为Tensor并进行归一化
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])  # 归一化到 [-1, 1]
])

# 加载 MNIST 数据集
train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# 生成器模型
class Generator(nn.Module):
    def __init__(self, z_dim=100):
        super(Generator, self).__init__()
        self.fc1 = nn.Linear(z_dim, 256)
        self.fc2 = nn.Linear(256, 512)
        self.fc3 = nn.Linear(512, 1024)
        self.fc4 = nn.Linear(1024, 28 * 28)  # 输出28x28的图像（MNIST）
        self.tanh = nn.Tanh()

    def forward(self, z):
        x = torch.relu(self.fc1(z))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = self.fc4(x)
        return self.tanh(x).view(-1, 1, 28, 28)  # reshape为28x28图像

# 判别器模型
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 256)
        self.fc4 = nn.Linear(256, 1)  # 输出是一个标量，表示“真实度”

    def forward(self, x):
        x = x.view(-1, 28 * 28)  # 展平图像
        x = F.leaky_relu(self.fc1(x), 0.2)  # 使用 F.leaky_relu
        x = F.leaky_relu(self.fc2(x), 0.2)
        x = F.leaky_relu(self.fc3(x), 0.2)
        x = self.fc4(x)
        return torch.sigmoid(x)  # 使用 sigmoid 激活函数，输出 [0,1] 范围的概率

# 创建生成器和判别器实例
z_dim = 100  # 噪声向量的维度
generator = Generator(z_dim)
discriminator = Discriminator()

# 使用Adam优化器
lr = 0.0002
optimizer_G = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))  # 生成器优化器
optimizer_D = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))  # 判别器优化器

# 损失函数
criterion = nn.BCELoss()

# 训练模型
num_epochs = 50
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
generator = generator.to(device)
discriminator = discriminator.to(device)
criterion = criterion.to(device)

for epoch in range(num_epochs):
    for real_images, _ in train_loader:
        # 创建真实标签和假标签
        real_labels = torch.ones(real_images.size(0), 1).to(device)
        fake_labels = torch.zeros(real_images.size(0), 1).to(device)

        # 将数据移到 GPU（如果可用）
        real_images = real_images.to(device)

        # 1. 训练判别器
        optimizer_D.zero_grad()

        # 计算真实图像损失
        output_real = discriminator(real_images)
        d_loss_real = criterion(output_real, real_labels)

        # 生成假的图像
        z = torch.randn(real_images.size(0), z_dim).to(device)
        fake_images = generator(z)

        # 计算假图像损失
        output_fake = discriminator(fake_images.detach())
        d_loss_fake = criterion(output_fake, fake_labels)

        # 总的判别器损失
        d_loss = d_loss_real + d_loss_fake
        d_loss.backward()
        optimizer_D.step()

        # 2. 训练生成器
        optimizer_G.zero_grad()

        # 计算生成器损失
        output_fake = discriminator(fake_images)
        g_loss = criterion(output_fake, real_labels)
        g_loss.backward()
        optimizer_G.step()

    print(f"Epoch [{epoch+1}/{num_epochs}], d_loss: {d_loss.item()}, g_loss: {g_loss.item()}")

# 生成图像
import matplotlib.pyplot as plt

# 生成一个批次的图像
z = torch.randn(64, z_dim).to(device)
generated_images = generator(z)

# 绘制生成的图像
fig, axes = plt.subplots(8, 8, figsize=(8, 8))
for i in range(8):
    for j in range(8):
        ax = axes[i, j]
        ax.imshow(generated_images[i * 8 + j].cpu().detach().numpy().squeeze(), cmap='gray')
        ax.axis('off')
plt.show()
