import sys
from logging.handlers import RotatingFileHandler
import logging
class Logger:
    """
    日志管理类（单例模式），支持控制台和文件双输出，自动轮转日志文件
    """
    _instance = None

    def __new__(cls, *args, **kwargs):
        """实现单例模式，确保全局只有一个日志实例"""
        if not cls._instance:
            cls._instance = super().__new__(cls)
            # 初始化时只执行一次配置
            cls._instance._initialized = False
        return cls._instance

    def __init__(
            self,
            log_file: str = "app.log",
            console_level: int = logging.INFO,
            file_level: int = logging.DEBUG,
            console_format: str = "%(asctime)s [%(levelname)s] %(message)s",
            file_format: str = "%(asctime)s [%(levelname)s] %(name)s:%(lineno)d - %(message)s"
    ):
        """初始化日志配置（单例模式下只执行一次）"""
        if getattr(self, '_initialized', False):
            return

        # 配置根日志记录器
        self.logger = logging.getLogger()
        self.logger.setLevel(min(console_level, file_level))

        # 1. 配置控制台处理器
        self.console_handler = logging.StreamHandler(sys.stdout)
        self.console_handler.setLevel(console_level)
        console_formatter = logging.Formatter(console_format, datefmt="%Y-%m-%d %H:%M:%S")
        self.console_handler.setFormatter(console_formatter)

        # 2. 配置文件处理器（带自动轮转）
        self.file_handler = RotatingFileHandler(
            filename=log_file,
            mode='a',
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding='utf-8'
        )
        self.file_handler.setLevel(file_level)
        file_formatter = logging.Formatter(file_format, datefmt="%Y-%m-%d %H:%M:%S")
        self.file_handler.setFormatter(file_formatter)

        # 移除旧处理器并添加新配置
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
        self.logger.addHandler(self.console_handler)
        self.logger.addHandler(self.file_handler)

        self._initialized = True

    def update_config(
            self,
            log_file: str = None,
            console_level: int = None,
            file_level: int = None,
            console_format: str = None,
            file_format: str = None
    ):
        """动态更新日志配置"""
        # 更新文件处理器配置
        if log_file:
            self.file_handler = RotatingFileHandler(
                filename=log_file,
                mode='a',
                maxBytes=10 * 1024 * 1024,
                backupCount=5,
                encoding='utf-8'
            )

        # 更新日志级别
        if console_level is not None:
            self.console_handler.setLevel(console_level)
        if file_level is not None:
            self.file_handler.setLevel(file_level)
            self.logger.setLevel(min(console_level or logging.INFO, file_level))

        # 更新日志格式
        if console_format:
            self.console_handler.setFormatter(
                logging.Formatter(console_format, datefmt="%Y-%m-%d %H:%M:%S")
            )
        if file_format:
            self.file_handler.setFormatter(
                logging.Formatter(file_format, datefmt="%Y-%m-%d %H:%M:%S")
            )

        # 应用更新
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
        self.logger.addHandler(self.console_handler)
        self.logger.addHandler(self.file_handler)

    @staticmethod
    def get_logger(name: str = None):
        """获取指定名称的日志记录器（自动继承根配置）"""
        return logging.getLogger(name)

import tools.hhh_path as my_path
import tools.hhh_date as my_date
# 使用示例
if __name__ == '__main__':
    path = f"../text_logging/{my_date.get_current_time()}/logging.txt"
    my_path.ensure_file_return_dir(path)
    # 初始化日志系统
    logger = Logger(
        log_file=path,
        console_level=logging.DEBUG,
        file_level=logging.DEBUG,
        console_format="[%(levelname)s] >> %(message)s",
        file_format="%(asctime)s | %(name)-15s | %(levelname)-8s | %(message)s"
    )

    # 获取日志记录器
    app_logger = Logger.get_logger("MAIN")
    module_logger = Logger.get_logger("MODULE")

    # 测试日志输出
    app_logger.debug("调试信息（文件和控制台均可见）")
    app_logger.info("普通信息（文件和控制台均可见）")
    module_logger.warning("模块警告信息")

    # 动态更新配置
    logger.update_config(
        console_level=logging.WARNING,
        console_format="[%(levelname)s] @ %(asctime)s - %(message)s"
    )
    app_logger.info("此信息将不再显示在控制台（仅文件可见）")