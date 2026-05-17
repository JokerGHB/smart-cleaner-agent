import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.vector_store import VectorStoreService
from utils.prompt_handler import load_rag_prompt
from langchain_core.prompts import PromptTemplate
from model.factory import chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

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
        """
        context_docs = self.retrieve_docs(query)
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