import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from abc import ABC, abstractmethod
from typing import Optional
from langchain_core.embeddings import Embeddings
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.chat_models.tongyi import BaseChatModel
from langchain_community.chat_models.tongyi import ChatTongyi
from utils.config_handler import model_conf

class BaseModelFactory(ABC):
    @abstractmethod
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        pass

class ChatModelFactory(BaseModelFactory):
    def generator(self) -> Optional[ChatTongyi]:
        """
        生成聊天模型
        :return: 聊天模型
        """
        return ChatTongyi(
            model_name=model_conf["chat_model_name"],
            streaming=True,  # 启用流式输出
            verbose=False
        )

class EmbeddingModelFactory(BaseModelFactory):
    def generator(self) -> Optional[Embeddings]:
        """
        生成嵌入模型
        :return: 嵌入模型
        """
        return DashScopeEmbeddings(model=model_conf["embedding_model_name"])

chat_model = ChatModelFactory().generator()
embedding_model = EmbeddingModelFactory().generator()
