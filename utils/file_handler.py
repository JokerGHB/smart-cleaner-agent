import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from logger_handler import logger
from langchain_community.document_loaders import PyPDFLoader, TextLoader


def get_file_md5_hex(file_path: str) -> str:
    """
    获取文件的 MD5 哈希值
    :param file_path: 文件路径
    :return: 文件的 MD5 哈希值
    """
    if not os.path.exists(file_path):
        logger.error(f"[MD5计算]文件不存在: {file_path}")
        return 
    if not os.path.isfile(file_path):
        logger.error(f"[MD5计算]路径不是文件: {file_path}")
        return 
    md5_obj = hashlib.md5()
    trunk_size = 4096
    try:
        with open(file_path, "rb") as f:
            while chunk := f.read(trunk_size):
                md5_obj.update(chunk)
        md5_hex = md5_obj.hexdigest()
        return md5_hex
    except Exception as e:
        logger.error(f"[MD5计算]文件读取错误: {str(e)}")
        return

def listdir_with_allowed(path: str, allowed_types: tuple[str]) -> list[str]:
    """
    列出目录下的所有文件，只返回指定类型的文件
    :param path: 目录路径
    :param allowed_types: 允许的文件类型元组
    :return: 目录下的所有文件，只返回指定类型的文件
    """
    files = []
    if not os.path.isdir(path):
        logger.error(f"[文件列表]路径不是目录: {path}")
        return allowed_types
    for f in os.listdir(path):
        if f.endswith(tuple(allowed_types)):
            files.append(os.path.join(path, f))
    return tuple(files)    

def pdf_loader(file_path: str, password: str=None) -> str:
    """
    加载 PDF 文件
    :param file_path: PDF 文件路径
    :return: PDF 文件内容
    """
    return PyPDFLoader(file_path, password=password).load()
   
def txt_loader(file_path: str) -> str:
    """
    加载 TXT 文件
    :param file_path: TXT 文件路径
    :return: TXT 文件内容
    """
    return TextLoader(file_path, encoding="utf-8").load()
