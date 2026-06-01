"""
RerankerService - 基于交叉编码器的二次排序服务

使用 FlagEmbedding 的 BGE-Reranker 模型对向量检索结果进行重新排序，
显著提升文档与查询的相关性排序质量。

架构位置：
  用户 query → Chroma 检索 (k=20) → Reranker 排序 → top 5 → LLM 回答
"""

import sys
import os

# 强制 huggingface_hub/transformers 只使用本地缓存，不发起任何网络请求
os.environ["HF_HUB_OFFLINE"] = "1"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config_handler import rerank_conf
from utils.logger_handler import logger
from utils.path_tool import get_abs_path
from langchain_core.documents import Document
from typing import Optional, Any
import types


def _prepare_for_model_patch(
    self,
    ids: list[int],
    pair_ids: list[int] | None = None,
    truncation: bool | str = True,
    max_length: int | None = None,
    padding: bool | str = False,
    **kwargs: Any,
) -> dict[str, list[int]]:
    """
    Monkey-patch 替代 transformers 5.x 中缺失的 prepare_for_model 方法。

    transformers 4.x 中原生的 prepare_for_model 负责：
      1. 截断（'only_second' 时只截断 pair_ids）
      2. 加入特殊标记（CLS / SEP）
      3. 生成 token_type_ids / attention_mask

    XLM-RoBERTa 特殊标记：CLS=0, SEP=2, PAD=1
    序列格式：[CLS] ids [SEP] pair_ids [SEP]
    """
    # ── 1. 截断 ──
    if max_length is not None and pair_ids is not None:
        special_tokens_count = 3  # CLS + SEP + SEP
        max_pair_len = max_length - special_tokens_count - len(ids)
        if max_pair_len < 0:
            ids = ids[:max_length - special_tokens_count - 200]  # 极短时均衡截断
            max_pair_len = max_length - special_tokens_count - len(ids)
        if len(pair_ids) > max_pair_len:
            pair_ids = pair_ids[:max_pair_len]

    # ── 2. 拼接特殊标记 ──
    input_ids = (
        [self.cls_token_id] + ids + [self.sep_token_id] + pair_ids + [self.sep_token_id]
        if pair_ids is not None
        else [self.cls_token_id] + ids + [self.sep_token_id]
    )

    # ── 3. 辅助张量 ──
    # XLM-RoBERTa 不使用 token_type_ids（type_vocab_size=1），但 pad() 方法需要该字段
    token_type_ids = [0] * len(input_ids)
    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": input_ids,
        "token_type_ids": token_type_ids,
        "attention_mask": attention_mask,
    }


class RerankerService:
    """
    二次排序服务

    对向量检索返回的候选文档，使用交叉编码器模型逐对计算(query, doc)相关性分数，
    按分数降序排列后返回最相关的 top_k 个文档。

    特性：
    - 懒加载：模型在首次调用 rerank() 时初始化，避免导入即下载
    - 可回退：use_reranker=false 时跳过排序，保留原始顺序
    - 日志记录：输出每个文档的得分供调优参考
    """

    def __init__(self):
        self._model = None
        self._model_name = rerank_conf["rerank_model_name"]
        self._top_k = rerank_conf["rerank_top_k"]
        self._use_reranker = rerank_conf["use_reranker"]
        self._device = rerank_conf["device"]
        self._batch_size = rerank_conf["batch_size"]
        self._cache_dir = get_abs_path(rerank_conf["cache_dir"])

    @staticmethod
    def _resolve_local_model_path(model_name: str, cache_dir: str) -> str:
        """
        在 HuggingFace 本地缓存中查找模型 snapshot 路径。

        HuggingFace 缓存结构：
            {cache_dir}/hub/models--{org}--{name}/snapshots/{hash}/

        参数：
        - model_name: 模型名，如 'BAAI/bge-reranker-v2-m3'
        - cache_dir: 缓存根目录

        返回：
        - snapshot 的绝对路径

        抛出：
        - FileNotFoundError: 如果模型不在本地缓存中
        """
        hub_dir = os.path.join(cache_dir, "hub")
        model_dir_name = "models--" + model_name.replace("/", "--")
        model_dir = os.path.join(hub_dir, model_dir_name)

        # 读取 refs/main 获取最新 snapshot hash
        refs_file = os.path.join(model_dir, "refs", "main")
        if not os.path.exists(refs_file):
            raise FileNotFoundError(
                f"[Reranker]模型 {model_name} 不在本地缓存中。\n"
                f"  期望路径: {refs_file}\n"
                f"  请先确保模型已下载到本地缓存目录: {hub_dir}"
            )

        with open(refs_file, "r") as f:
            snapshot_hash = f.read().strip()

        snapshot_dir = os.path.join(model_dir, "snapshots", snapshot_hash)
        if not os.path.isdir(snapshot_dir):
            raise FileNotFoundError(
                f"[Reranker]模型缓存目录 {snapshot_dir} 不存在，缓存可能已损坏。"
            )

        return snapshot_dir

    def _lazy_init_model(self):
        """
        懒加载 reranker 模型（从本地缓存加载，不联网）

        仅在首次调用 rerank() 且 use_reranker=True 时初始化。
        直接从 HuggingFace 本地缓存中加载模型，不再联网下载。
        """
        if self._model is not None:
            return

        # 从本地缓存中定位模型文件
        model_path = self._resolve_local_model_path(self._model_name, self._cache_dir)
        logger.info(f"[Reranker]从本地缓存加载模型: {model_path}")

        logger.info(f"[Reranker]正在加载模型: {self._model_name} (device={self._device})")
        try:
            from FlagEmbedding import FlagReranker
            self._model = FlagReranker(
                model_path,              # 直接使用本地路径
                use_fp16=False,          # CPU 模式下关闭 FP16
                device=self._device,
                batch_size=self._batch_size,
            )
            logger.info(f"[Reranker]模型 {self._model_name} 加载完成")

            # ── 兼容 transformers 5.x ──
            # transformers 5.x 移除了 XLMRobertaTokenizer 的 prepare_for_model 方法，
            # 而 FlagEmbedding 1.4.0 的 BaseReranker.compute_score_single_gpu() 依赖它。
            # 此处 monkey-patch 补上缺失方法，避免修改三方库。
            tokenizer = self._model.tokenizer
            if not hasattr(tokenizer, 'prepare_for_model'):
                logger.info("[Reranker]tokenizer 缺少 prepare_for_model，执行 monkey-patch")
                tokenizer.prepare_for_model = types.MethodType(_prepare_for_model_patch, tokenizer)
        except ImportError:
            logger.error(
                "[Reranker]请先安装 FlagEmbedding: pip install FlagEmbedding"
            )
            raise
        except Exception as e:
            logger.error(f"[Reranker]模型加载失败: {e}", exc_info=True)
            raise

    def rerank(self, query: str, documents: list[Document]) -> list[Document]:
        """
        对检索结果进行重排序

        参数：
        - query: 用户原始查询
        - documents: 向量检索返回的候选文档列表

        返回：
        - 重排序后的文档列表（最多 rerank_top_k 个）

        注意：
        - 当 use_reranker=False 时，直接返回原始列表的前 rerank_top_k 个
        - 当 documents 为空时，直接返回空列表
        """
        if not documents:
            logger.warning("[Reranker]无文档可排序")
            return []

        if not self._use_reranker:
            logger.info("[Reranker]use_reranker=false，跳过重排序，取前 %d 个", self._top_k)
            return documents[:self._top_k]

        # 懒加载模型
        self._lazy_init_model()

        # 准备 (query, doc_text) 对
        doc_texts = [doc.page_content for doc in documents]
        pairs = [[query, text] for text in doc_texts]

        logger.info(
            "[Reranker]开始重排序: query='%s', 候选文档数=%d, 保留=%d",
            query[:50], len(documents), self._top_k
        )

        # 计算相关性分数
        scores = self._model.compute_score(pairs)

        # 确保 scores 是一维列表（当输入为单条时可能返回标量）
        if isinstance(scores, (int, float)):
            scores = [scores]

        # 将 (文档, 分数) 配对并按分数降序排列
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        # 日志记录排序结果
        logger.info("[Reranker]排序结果:")
        for rank, (doc, score) in enumerate(scored_docs[:self._top_k], 1):
            logger.info(
                "  #%d (score=%.4f) | %s...",
                rank, score, doc.page_content[:60].replace("\n", " ")
            )

        # 取 top_k 个文档
        top_docs = [doc for doc, _ in scored_docs[:self._top_k]]
        logger.info(
            "[Reranker]重排序完成: %d -> %d 个文档",
            len(documents), len(top_docs)
        )

        return top_docs


# 模块级单例（懒加载，只有调用 rerank 时才初始化模型）
_reranker_instance: Optional[RerankerService] = None


def get_reranker() -> RerankerService:
    """获取 RerankerService 单例"""
    global _reranker_instance
    if _reranker_instance is None:
        _reranker_instance = RerankerService()
    return _reranker_instance


if __name__ == "__main__":
    # 简单测试
    from langchain_core.documents import Document

    reranker = get_reranker()
    test_docs = [
        Document(page_content="扫地机器人激光导航技术详解，LDS测距原理"),
        Document(page_content="扫地机器人售后服务政策，保修期三年"),
        Document(page_content="拖地功能使用说明，水箱安装与拆卸"),
    ]
    result = reranker.rerank("扫地机器人如何导航", test_docs)
    print("\n重排序结果:")
    for i, doc in enumerate(result, 1):
        print(f"  #{i}: {doc.page_content}")
