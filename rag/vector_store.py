import os
import sys

# 强制 huggingface_hub/transformers 只使用本地缓存，不发起任何网络请求
os.environ["HF_HUB_OFFLINE"] = "1"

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
        self._persist_dir = get_abs_path(chroma_conf["persist_directory"])
        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],
            persist_directory=self._persist_dir,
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

    def load_documents(self, rebuild: bool = False):
        """
        加载文档到向量存储

        参数：
        - rebuild: 如为 True，则清空向量数据库和 MD5 记录后重新构建（推荐在修改知识库文件后使用）
        """
        md5_store_path = get_abs_path(chroma_conf["md5_hex_store"])

        if rebuild:
            logger.info("[重建模式]清空向量数据库与 MD5 记录，全量重建")
            if os.path.exists(self._persist_dir):
                import shutil
                shutil.rmtree(self._persist_dir)
            if os.path.exists(md5_store_path):
                os.remove(md5_store_path)
            self.vector_store = Chroma(
                collection_name=chroma_conf["collection_name"],
                persist_directory=self._persist_dir,
                embedding_function=embedding_model,
            )

        # 检查集合是否为空，如果为空则忽略 md5.text 记录（数据库被重置过）
        db_is_empty = self.vector_store._collection.count() == 0
        if db_is_empty and os.path.exists(md5_store_path):
            logger.warning("[文件加载]向量库为空但 md5.text 存在记录，忽略 md5.text 并重新加载所有文件")
            os.remove(md5_store_path)

        def check_md5(md5_for_check: str):
            if not os.path.exists(md5_store_path):
                open(md5_store_path, "w").close()
                return False
            with open(md5_store_path, "r", encoding="utf-8") as f:
                return any(line.strip() == md5_for_check for line in f)

        def save_md5(md5_to_save: str):
            with open(md5_store_path, "a", encoding="utf-8") as f:
                f.write(md5_to_save + "\n")

        def get_file_documents(read_path: str):
            if read_path.endswith(".pdf"):
                return pdf_loader(read_path)
            if read_path.endswith(".txt"):
                return txt_loader(read_path)
            return []

        allow_files_path: list[str] = listdir_with_allowed(
            get_abs_path(chroma_conf["data_path"]),
            tuple(chroma_conf["allow_knowledge_file_type"])
        )

        for path in allow_files_path:
            md5 = get_file_md5_hex(path)

            if check_md5(md5):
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
                save_md5(md5)
                logger.info(f"[文件加载]文件 {path} 加载完成")

            except Exception as e:
                logger.error(f"[文件加载]文件 {path} 加载错误: {str(e)}", exc_info=True)
                continue
       
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="向量数据库构建工具")
    parser.add_argument("--rebuild", action="store_true", help="清空后全量重建（修改知识库文件后使用）")
    args = parser.parse_args()

    vector = VectorStoreService()
    vector.load_documents(rebuild=args.rebuild)
    retriever = vector.get_retriever()
    results = retriever.invoke("迷路")
    for result in results:
        print(result.page_content)
        print("="*50)
