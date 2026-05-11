import hashlib
import time
from typing import List, Tuple, Optional

import requests
from sentence_transformers import CrossEncoder
import torch

from config import cache


class DocumentFilterReranker:
    """
    轻量级文档过滤与重排模块
    使用 BAAI/bge-reranker-base 做相关性估计
    """

    def __init__(self,
                 model_name: str = "BAAI/bge-reranker-base",
                 device: Optional[str] = None,
                 batch_size: int = 16,
                 filter_threshold: float = 0.10):
        """
        :param model_name: reranker 模型名称
        :param device: "cpu" / "cuda" / None 自动检测
        :param batch_size: 批处理大小
        :param filter_threshold: 文档过滤的最低相关性阈值
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        while True:
            try:
                self.model = CrossEncoder(model_name, device=device)
                break
            except requests.exceptions.SSLError as e:
                time.sleep(10)
        self.batch_size = batch_size
        self.filter_threshold = filter_threshold

    # ---------------------------------------------------------
    #                核心推理函数
    # ---------------------------------------------------------
    def _predict_scores(self, query: str, docs: List[str]) -> List[float]:
        """
        批处理计算每个文档与 query 的相关性分数
        """
        pairs = [(query, doc) for doc in docs]
        scores = []

        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i: i + self.batch_size]
            s = self.model.predict(batch)
            scores.extend(s)

        return scores

    # ---------------------------------------------------------
    #                对外接口：过滤 + 重排
    # ---------------------------------------------------------
    # def filter_and_rerank(self,
    #                       query: str,
    #                       docs: List[str],
    #                       top_k: int = 5) -> List[Tuple[str, float]]:
    #     """
    #     主函数：过滤 + 重排
    #
    #     :return: List[(doc, score)] 按相关性从高到低排序
    #     """
    #     if not docs:
    #         return []
    #
    #     scores = self._predict_scores(query, docs)
    #
    #     # 过滤（剔除无关文档）
    #     filtered = [(doc, score) for doc, score in zip(docs, scores)
    #                 if score >= self.filter_threshold]
    #
    #     if not filtered:
    #         # 如果全被过滤掉，至少返回最高分的那个
    #         max_idx = scores.index(max(scores))
    #         return [(docs[max_idx], scores[max_idx])]
    #
    #     # 按分数排序
    #     filtered.sort(key=lambda x: x[1], reverse=True)
    #
    #     return filtered[:top_k]

    def filter_and_rerank(self,
                          query: str,
                          docs: List[str],
                          top_k: int = 5) -> List[Tuple[str, float]]:
        """
        主函数：过滤 + 重排（带 diskcache 缓存）
        缓存 Key = SHA256(query + joined_docs)
        """

        if not docs:
            return []

        # ===== 1. 构造稳定哈希 Key =====
        key_raw = query + "\n".join(docs)
        key = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()

        # ===== 2. 尝试从缓存读取 =====
        cached = cache.get(key, default=None)
        if cached is not None:
            return cached

        # ===== 3. 没命中缓存 → 真正计算 =====
        scores = self._predict_scores(query, docs)

        # 过滤
        filtered = [(doc, score) for doc, score in zip(docs, scores)
                    if score >= self.filter_threshold]

        if not filtered:
            max_idx = scores.index(max(scores))
            result = [(docs[max_idx], scores[max_idx])]
        else:
            filtered.sort(key=lambda x: x[1], reverse=True)
            result = filtered[:top_k]

        # ===== 4. 写入缓存（采用 pickle，确保对象可序列化） =====
        # 注意：result 是小对象，不会触发 sqlite 过大 BLOB
        cache.set(key, result)

        return result

    # ---------------------------------------------------------
    #       可选：只做 rerank（不做过滤）
    # ---------------------------------------------------------
    def rerank_only(self,
                    query: str,
                    docs: List[str],
                    top_k: int = 5) -> List[Tuple[str, float]]:
        scores = self._predict_scores(query, docs)
        results = list(zip(docs, scores))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]


DocRanker = DocumentFilterReranker(filter_threshold=0.10)
