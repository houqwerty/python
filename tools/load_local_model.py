import torch
from collections import OrderedDict


def load_local_model(model, checkpoint_path, device):
    """
    加载本地保存的模型权重，解决KeyError问题

    Args:
        model: 未加载权重的模型实例
        checkpoint_path: 保存的模型权重路径（.pth文件）
        device: 运行设备（'cuda' 或 'cpu'）

    Returns:
        加载权重后的模型
    """
    try:
        # 1. 加载检查点文件
        checkpoint = torch.load(checkpoint_path, map_location=device)
        print(f"✅ 检查点已加载，文件路径: {checkpoint_path}")

        # 2. 调试：打印检查点中的所有键名
        print("🔑 检查点包含的键:", list(checkpoint.keys()))

        # 3. 自动检测状态字典键名
        state_dict = None
        possible_keys = ['model_state_dict', 'state_dict', 'model', 'state']

        for key in possible_keys:
            if key in checkpoint:
                state_dict = checkpoint[key]
                print(f"🔍 使用键名: {key}")
                break

        # 4. 处理多GPU训练导致的前缀问题
        if state_dict is None:
            # 尝试直接使用整个checkpoint作为state_dict
            state_dict = checkpoint
            print("⚠️ 未找到标准键名，尝试直接加载整个check点")

        # 5. 移除可能的'module.'前缀
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k.replace('module.', '')  # 处理DataParallel前缀
            new_state_dict[name] = v

        # 6. 加载状态字典（允许部分匹配）
        model.load_state_dict(new_state_dict, strict=False)
        print("🔄 模型权重已加载（部分匹配模式）")

        # 7. 验证模型加载结果
        missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
        if missing:
            print(f"⚠️ 缺失参数: {missing}")
        if unexpected:
            print(f"⚠️ 意外参数: {unexpected}")

        return model

    except Exception as e:
        # 8. 详细的错误处理
        print(f"❌ 加载模型时出错: {e}")
        print("\n💡 调试建议:")
        print("1. 检查保存模型时使用的键名（可能是 'state_dict' 或自定义名称）")
        print("2. 确认模型结构是否与保存时一致")
        print("3. 尝试使用 torch.load() 直接打印检查点内容")
        print("4. 检查PyTorch版本兼容性（保存/加载环境应一致）")
        raise