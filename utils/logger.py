import logging
import os

from config import ROOT_PATH


class Logger:
    def __init__(self, name, log_file, level=logging.INFO, log_dir=os.path.join(ROOT_PATH, "logs"), to_console=True):
        """
        初始化日志类
        :param name: 日志记录器的名称
        :param log_file: 日志文件的名称（不包括路径）
        :param level: 日志级别，默认为 INFO
        :param log_dir: 日志文件存储的目录，默认为 "logs"
        :param to_console: 是否将日志输出到控制台，默认为 True
        """
        self.name = name
        self.log_file = log_file
        self.level = level
        self.log_dir = log_dir
        self.to_console = to_console

        # 创建日志目录（如果不存在）
        os.makedirs(self.log_dir, exist_ok=True)

        # 完整的日志文件路径
        self.full_log_path = os.path.join(self.log_dir, self.log_file)

        # 创建 logger
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)

        # 创建文件处理器，并设置编码为 UTF-8
        file_handler = logging.FileHandler(self.full_log_path, encoding='utf-8')
        file_handler.setLevel(level)

        # 创建日志格式
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)

        # 添加文件处理器到 logger
        self.logger.addHandler(file_handler)

        # 如果需要输出到控制台
        if self.to_console:
            # 创建控制台处理器，并设置编码为 UTF-8
            console_handler = logging.StreamHandler()
            console_handler.setLevel(level)
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)

    def get_logger(self):
        """
        返回配置好的 logger
        """
        return self.logger


# 使用示例
if __name__ == "__main__":
    # 创建日志类实例，日志写入文件和控制台
    log1 = Logger(__name__, "app.log")
    logger1 = log1.get_logger()
    logger1.info("This will be written to both file and console")

    # 创建日志类实例，日志只写入文件
    log2 = Logger(__name__, "app_no_console.log", to_console=False)
    logger2 = log2.get_logger()
    logger2.info("This will be written only to file")
