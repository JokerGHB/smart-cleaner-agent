import sys
import os

# 强制 huggingface_hub/transformers 只使用本地缓存，不发起任何网络请求
os.environ["HF_HUB_OFFLINE"] = "1"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.vector_store import VectorStoreService
from rag.reranker import get_reranker
from utils.config_handler import rerank_conf
from utils.prompt_handler import load_rag_prompt
from langchain_core.prompts import PromptTemplate
from model.factory import chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from utils.logger_handler import logger

# 简单查询模式——命中这些模式的查询跳过 Reranker 以提升效率
_SIMPLE_QUERY_PATTERNS = [
    "你好", "您好", "hello", "hi", "嗨",
    "早上好", "下午好", "晚上好",
    "谢谢", "感谢", "多谢",
    "再见", "拜拜", "bye",
    "你是谁", "你叫什么", "你能做什么", "有什么功能",
]


def _is_simple_query(query: str) -> bool:
    """判断查询是否为简单问题（问候、自我介绍等），是则跳过 Reranker。"""
    q = query.strip()
    if not q or len(q) <= 3:
        return True
    if q in _SIMPLE_QUERY_PATTERNS:
        return True
    if any(q.startswith(p) for p in _SIMPLE_QUERY_PATTERNS):
        return True
    return False


class RAGSummarizeService:
    def __init__(self):
        self.vector_store = VectorStoreService()
        self.retriever = self.vector_store.get_retriever()
        self.prompt_text = load_rag_prompt()
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)
        self.model = chat_model
        self.chain = self._init_chain()

    def _init_chain(self):
        """
        初始化链
        """
        chain = self.prompt_template | self.model | StrOutputParser()
        return chain

    def retrieve_docs(self,query: str) -> list[Document]:
        """
        检索文档
        """
        return self.retriever.invoke(query)

    def rag_summarize(self,query: str) -> str:
        """
        RAG 摘要

        流程：向量检索 → [Reranker 二次排序] → 拼接 context → LLM 生成
        当 rerank_conf.use_reranker=True 时启用二次排序，否则跳过。
        """
        context_docs = self.retrieve_docs(query)

        # 二次排序：使用交叉编码器对检索结果重新排序
        # 简单问题（问候、自我介绍等）跳过 reranker 以提高效率
        if rerank_conf.get("use_reranker", True):
            if _is_simple_query(query):
                logger.info(f"[RAG]简单查询，跳过 reranker: {query}")
            else:
                reranker = get_reranker()
                context_docs = reranker.rerank(query, context_docs)

        context=""
        counter = 0
        for doc in context_docs:
            counter += 1
            context += f"参考资料{counter}. {doc.page_content} | 源数据：{doc.metadata}\n"
        return self.chain.invoke(
            {
                "input": query,
                "context": context
            }
        )

if __name__ == "__main__":
    rag_service = RAGSummarizeService()
    print(rag_service.rag_summarize("小户型适合那些扫地机器人"))