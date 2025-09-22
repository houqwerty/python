import torch

# 检查 GPU 是否可用
is_cuda_available = torch.cuda.is_available()
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {is_cuda_available}")

# 如果可用，打印 GPU 信息
if is_cuda_available:
    print(f"Device Count: {torch.cuda.device_count()}")
    print(f"Current Device Name: {torch.cuda.get_device_name(0)}")