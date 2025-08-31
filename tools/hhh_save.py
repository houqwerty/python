import os
import shutil
import torch

def save_checkpoint(
        model,
        optimizer,
        current_epoch,
        current_loss,
        checkpoint_dir,
        model_name = 'test',
        is_best=False,
        additional_info=None
):
    """
    保存训练检查点，包含模型状态、优化器状态及训练元数据

    参数:
        model (nn.Module): 训练中的模型实例
        optimizer (Optimizer): 优化器实例
        current_epoch (int): 当前训练轮次
        current_loss (float): 当前损失值
        best_acc (float): 历史最佳准确率
        checkpoint_dir (str): 检查点保存目录
        is_best (bool): 是否为当前最佳模型
        additional_info (dict): 自定义扩展信息
    """
    # 确保目录存在
    os.makedirs(checkpoint_dir, exist_ok=True)

    # 构建检查点字典
    checkpoint = {
        'epoch': current_epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': current_loss,
    }

    # 合并自定义信息
    if additional_info:
        checkpoint.update(additional_info)

    # 生成标准检查点路径
    checkpoint_path = os.path.join(
        checkpoint_dir,
        f'{model_name}_{current_loss}_checkpoint_epoch_{current_epoch}.pth'
    )

    # 保存检查点
    torch.save(checkpoint, checkpoint_path)
    print(f"✅ 检查点已保存至: {checkpoint_path} (Epoch {current_epoch})")

    # 特殊处理最佳模型
    if is_best:
        best_model_path = os.path.join(checkpoint_dir, 'best_model.pth')
        shutil.copyfile(checkpoint_path, best_model_path)
        print(f"🏆 最佳模型已更新: {best_model_path}")


def create_file_with_dirs(file_path):
    # 获取文件的目录路径
    directory = os.path.dirname(file_path)
    # 如果目录不为空且不存在，创建目录
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
        print(f"目录 {directory} 已创建")

    # 检查文件是否存在
    if not os.path.exists(file_path):
        # 创建空文件
        with open(file_path, 'w') as f:
            pass
        print(f"文件 {file_path} 已创建")
    else:
        print(f"文件 {file_path} 已存在")

    # 返回文件目录
    return directory
def save_text_to_file(text, file_path, dir = None):
    """
    将一段文字保存到指定文件中

    Args:
        text (str): 要保存的文字内容
        file_path (str): 文件保存路径
    """
    try:
        if dir == None:
            with open(file_path, 'a', encoding='utf-8') as file:
                file.write(text + '\n')
        else:
            with open(dir + file_path, 'a', encoding='utf-8') as file:
                file.write(text + '\n')
    except Exception as e:
        print(f"保存文件时出错: {e}")
# if __name__ == "__main__":
    # # 假设已有以下组件
    # model = ...  # 你的模型实例
    # optimizer = ...  # 优化器实例
    # current_epoch = 10
    # current_loss = 0.023
    # best_acc = 0.925
    #
    # # 保存常规检查点
    # save_checkpoint(
    #     model=model,
    #     optimizer=optimizer,
    #     current_epoch=current_epoch,
    #     current_loss=current_loss,
    #     checkpoint_dir="./saved_models"
    # )
# save_text_to_file('1', f'../text/{date.get_current_time()}/test_faster_rcnn.txt')
