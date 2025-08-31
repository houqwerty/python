import torch
import os

def save_checkpoint(model, optimizer, scheduler, epoch, step, best_val_acc, save_dir):
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),  # 学习率调度器状态[4](@ref)
        "epoch": epoch,
        "step": step,
        "best_val_acc": best_val_acc,
        "random_state": torch.get_rng_state()  # 保存随机种子[4](@ref)
    }
    # 创建目录
    os.makedirs(save_dir, exist_ok=True)
    # 保存文件（如每5个epoch）
    checkpoint_path = f"{save_dir}/checkpoint_epoch_{epoch}.pth"
    torch.save(checkpoint, checkpoint_path)
    print(f"Saved checkpoint at epoch {epoch}")

def save_checkpoint(model, optimizer, scheduler, epoch, step, best_val_acc, save_dir):
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),  # 学习率调度器状态[4](@ref)
        "epoch": epoch,
        "step": step,
        "best_val_acc": best_val_acc,
        "random_state": torch.get_rng_state()  # 保存随机种子[4](@ref)
    }
    # 创建目录
    os.makedirs(save_dir, exist_ok=True)
    # 保存文件（如每5个epoch）
    checkpoint_path = f"{save_dir}/checkpoint_epoch_{epoch}.pth"
    torch.save(checkpoint, checkpoint_path)
    print(f"Saved checkpoint at epoch {epoch}")