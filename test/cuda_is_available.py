import torch
import albumentations
import matplotlib
import torchvision
# 检查是否有可用的 GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 检查 PyTorch 是否支持 CUDA
if torch.cuda.is_available():
    print(f"CUDA Version: {torch.version.cuda}")
else:
    print("CUDA is not available.")

print("torch_version:", torch.__version__)
print("torchvision_version", torchvision.__version__)

# 打印当前设备
print(f'当前设备: {device}')

# 创建一个张量并移动到指定设备（GPU 或 CPU）
x = torch.randn(3, 3)
x = x.to(device)

# 打印张量所在设备
print(f'张量 x 所在设备: {x.device}')

# 定义一个简单模型，并将其移动到设备
model = torch.nn.Linear(3, 1)
model = model.to(device)

# 打印模型所在设备
print(f'模型所在设备: {next(model.parameters()).device}')
