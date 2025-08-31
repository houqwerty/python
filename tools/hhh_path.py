from pathlib import Path
import os
import tools.hhh_date as hhh_date
def ensure_file_return_dir(file_path: str, content: str = "", mode: str = 'w') -> str:
    """
    确保文件存在（不存在则创建），并返回其所在目录的绝对路径

    :param file_path: 目标文件路径（相对/绝对）
    :param content: 文件初始内容（默认为空）
    :param mode: 文件写入模式（'w'覆盖/'a'追加/'x'排他创建）
    :return: 文件所在目录的绝对路径
    :raises FileExistsError: 使用 'x' 模式但文件已存在
    :raises OSError: 目录创建或文件写入失败（如权限不足）
    """
    path = Path(file_path).resolve()  # 转换为绝对路径
    parent_dir = path.parent

    # 创建父目录（包括多级目录）
    parent_dir.mkdir(parents=True, exist_ok=True)  # [2,3,4](@ref)

    # 处理文件存在性及写入模式
    if not path.exists():
        path.touch()  # 创建空文件[3,9](@ref)

    # 写入内容（根据模式处理）
    try:
        if mode == 'x':
            if path.exists():
                raise FileExistsError(f"文件已存在: {path}")  # [9,11](@ref)
            path.write_text(content)
        else:
            with path.open(mode) as f:  # 安全写入[2,4](@ref)
                if content:
                    f.write(content)
    except (IOError, PermissionError) as e:
        raise OSError(f"文件操作失败: {e}") from e

    return str(parent_dir)  # 返回目录绝对路径[13](@ref)
if __name__ == '__main__':
    path = f"../text/{hhh_date.get_current_time()}/test_faster_rcnn.txt"
    path = ensure_file_return_dir(path)
    print(path)