import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_chroma import Chroma

from utils.config_handler import chroma_conf
from utils.file_handler import get_file_md5_hex, listdir_with_allowed, pdf_loader, txt_loader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from model.factory import embedding_model
from utils.path_tool import get_abs_path
from utils.logger_handler import logger

class VectorStoreService:
    def __init__(self):
        """
        初始化向量存储服务
        """
        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],
            persist_directory=chroma_conf["persist_directory"],
            embedding_function=embedding_model,
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"],
            chunk_overlap=chroma_conf["chunk_overlap"],
            separators=chroma_conf["separators"],
            length_function=len,
        )
    
    def get_retriever(self):
        """
        获取检索器
        """
        return self.vector_store.as_retriever(search_kwargs={"k": chroma_conf["k"]})

    def load_documents(self):
        """
        加载文档到向量存储
        """
        def check_md5_hex(md5_for_check: str):
            """
            检查 MD5 哈希值是否存在
            :param md5_for_check: 要检查的 MD5 哈希值
            :return: 如果存在则返回 True，否则返回 False
            """
            if not os.path.exists(get_abs_path(chroma_conf["md5_hex_store"])):
                open(get_abs_path(chroma_conf["md5_hex_store"]), "w").close()
                return False
            with open(get_abs_path(chroma_conf["md5_hex_store"]), "r", encoding="utf-8") as f:
                for line in f.readlines():
                    if line.strip() == md5_for_check:
                        return True
                return False

        def save_md5_hex(md5_for_check: str):
            """
            保存 MD5 哈希值到文件
            """
            with open(get_abs_path(chroma_conf["md5_hex_store"]), "a", encoding="utf-8") as f:
                f.write(md5_for_check + "\n")

        def get_file_documents(read_path: str):
            """
            获取文件文档
            """
            if read_path.endswith(".pdf"):
                return pdf_loader(read_path)
            if read_path.endswith(".txt"):
                return txt_loader(read_path)
            return []

        allow_files_path: list[str] = listdir_with_allowed(
            chroma_conf["data_path"],
            tuple(chroma_conf["allow_knowledge_file_type"])
        )

        for path in allow_files_path:
            md5 = get_file_md5_hex(path)

            if check_md5_hex(md5):
                logger.info(f"[文件加载]文件 {path} 已存在，跳过加载")
                continue
            
            try:
                documents: list[document] = get_file_documents(path)

                if not documents:
                    logger.warning(f"[文件加载]文件 {path} 为空，跳过加载")
                    continue

                split_documents: list[document] = self.splitter.split_documents(documents)

                if not split_documents:
                    logger.warning(f"[文件加载]文件 {path} 分块为空，跳过加载")
                    continue

                self.vector_store.add_documents(split_documents)
                save_md5_hex(md5)
                logger.info(f"[文件加载]文件 {path} 加载完成")
                
            except Exception as e:
                logger.error(f"[文件加载]文件 {path} 加载错误: {str(e)}",exc_info=True)
                continue
       
if __name__ == "__main__":
    vector = VectorStoreService()
    vector.load_documents()
    retriever = vector.get_retriever()
    results = retriever.invoke("迷路")
    for result in results:
        print(result.page_content)
        print("="*50)
