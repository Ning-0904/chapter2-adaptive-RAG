"""
用于判定检索文档是否命中Gold Context
"""

import os

import torch
from sentence_transformers import SentenceTransformer, util


class EmbeddingMatcher:
    """
    轻量级语义匹配类：
    - 支持本地模型路径
    - 支持 GPU
    - 一次性构建候选 embedding 索引
    - 查询某句是否存在于候选列表中
    """

    def __init__(self, model_path=r"E:\Code\0730LLM\Model\all-MiniLM-L6-v2", use_gpu=True):
        """
        model_path: 本地模型路径或 huggingface 模型名
        use_gpu: 是否启用 GPU
        """

        device = 'cuda' if (use_gpu and torch.cuda.is_available()) else 'cpu'
        self.device = device

        # 加载模型
        # self.model = SentenceTransformer(model_path, device=device)
        self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device=device)

        self.candidates = []
        self.embeddings = None

    def build_index(self, sentences):
        """
        构建候选列表索引（句向量）。
        sentences: list[str]
        """
        self.candidates = sentences
        self.embeddings = self.model.encode(sentences, convert_to_tensor=True, device=self.device)

    def query(self, query_sentence, threshold=0.80):
        """
        判断 query_sentence 是否语义等价地存在于候选列表中。
        返回：(bool, best_match_str, similarity)
        """

        if self.embeddings is None:
            raise ValueError("请先调用 build_index(sentences) 构建索引")

        q_emb = self.model.encode(query_sentence, convert_to_tensor=True, device=self.device)

        # 相似度：[1 x N]
        sims = util.cos_sim(q_emb, self.embeddings)[0]

        best_idx = int(torch.argmax(sims).item())
        best_score = float(sims[best_idx])
        best_text = self.candidates[best_idx]

        return best_score >= threshold, best_text, best_score


if __name__ == '__main__':
    print(os.listdir(r"E:\Code\0730LLM\Model\all-MiniLM-L6-v2"))
    # 1. 初始化匹配器（会加载本地模型）
    matcher = EmbeddingMatcher(
        model_path=r"E:\Code\0730LLM\Model\all-MiniLM-L6-v2",
        use_gpu=True
    )

    # 2. 构建候选列表
    candidates = [
        "(Wojna polsko-ruska) is a 2009 Polish film directed by Xawery Żuławski...",
        "This is another sentence.",
        "Completely unrelated text."
    ]
    matcher.build_index(candidates)

    # 3. 查询（判断 query 是否在 candidates 中）
    query = "Polish-Russian War (Wojna polsko-ruska) is a 2009 Polish film directed by Xawery Żuławski..."

    is_match, best_text, score = matcher.query(query, threshold=0.90)

    # 4. 打印结果
    print("是否匹配：", is_match)
    print("最接近的候选句：", best_text)
    print("相似度：", score)
