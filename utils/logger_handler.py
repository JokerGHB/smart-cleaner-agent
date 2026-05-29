import sys
from datetime import datetime
import os
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from path_tool import get_abs_path

LOG_ROOT = get_abs_path("logs")

os.makedirs(LOG_ROOT, exist_ok=True)

DEFAULT_LOG_FORMAT = logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s"
)

def get_logger(
    name: str = "agent",
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG,
    log_file = None,
) -> logging.Logger:
    """
    获取日志记录器
    :param name: 日志记录器名称
    :return: 日志记录器
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(DEFAULT_LOG_FORMAT)

    logger.addHandler(console_handler)
    
    if not log_file:
        log_file = os.path.join(LOG_ROOT, f"{name}_{datetime.now().strftime('%Y%m%d')}.log")

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(file_level)
    file_handler.setFormatter(DEFAULT_LOG_FORMAT)

    logger.addHandler(file_handler)
    
    return logger

logger = get_logger()

if __name__ == "__main__":
    logger.info("这是一条 info 日志")
    logger.error("这是一条 error 日志")
    logger.warning("这是一条 warning 日志")
    logger.debug("这是一条 debug 日志")
