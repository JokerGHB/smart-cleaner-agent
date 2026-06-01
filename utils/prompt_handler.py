import sys
import os
from functools import lru_cache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from path_tool import get_abs_path
from config_handler import prompts_conf
from logger_handler import logger


@lru_cache(maxsize=None)
def load_system_prompt() -> str:
    """
    加载系统提示（带缓存，只从磁盘读取一次）
    :return: 系统提示
    """
    try:
        system_prompt_path = get_abs_path(prompts_conf["main_prompt_path"])
    except Exception as e:
        logger.error(f"[系统提示加载]配置文件错误没有main_prompt_path配置")
        raise e
    try:
        with open(system_prompt_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.error(f"[系统提示加载]解析系统提示词错误: {str(e)}")
        raise e

@lru_cache(maxsize=None)
def load_rag_prompt() -> str:
    """
    加载 RAG 提示（带缓存，只从磁盘读取一次）
    :return: RAG 提示
    """
    try:
        rag_prompt_path = get_abs_path(prompts_conf["rag_prompt_path"])
    except Exception as e:
        logger.error(f"[RAG 提示加载]配置文件错误没有rag_prompt_path配置")
        raise e
    try:
        with open(rag_prompt_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.error(f"[RAG 提示加载]解析RAG 提示提示词错误: {str(e)}")
        raise e

@lru_cache(maxsize=None)
def load_report_prompt() -> str:
    """
    加载报告提示（带缓存，只从磁盘读取一次）
    :return: 报告提示
    """
    try:
        report_prompt_path = get_abs_path(prompts_conf["report_prompt_path"])
    except Exception as e:
        logger.error(f"[报告提示加载]配置文件错误没有report_prompt_path配置")
        raise e
    try:
        with open(report_prompt_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.error(f"[报告提示加载]解析报告提示词错误: {str(e)}")
        raise e

if __name__ == "__main__":
    print(load_report_prompt())
