from datetime import datetime

def get_current_time(format: str = "%Y-%m-%d %H-%M-%S") -> str:
    """
    返回当前时间的格式化字符串
    :param format: 时间格式（可选），默认 "%Y-%m-%d %H:%M:%S"
    :return: 格式化后的时间字符串
    """
    return datetime.now().strftime(format)
if __name__ == '__main__':
    print(get_current_time("%Y-%m-%d"))