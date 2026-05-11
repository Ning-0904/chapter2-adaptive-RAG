"""
过滤器
"""
import os

import nltk
from sentence_transformers import SentenceTransformer, CrossEncoder, util
from diskcache import Cache
import torch

cache = Cache("cache")

# ===== 全局模型加载，避免重复初始化 =====
# 轻量 embedding 模型，用于粗排
_embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 可选 cross-encoder，用于 rerank（更精确，但速度慢）
try:
    _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
except:
    _reranker = None  # 没下好模型就不用


@cache.memoize()
def filter_relevant_docs(query, docs, threshold=0, use_gpu=True, top_k=5, use_rerank=True):
    """
    根据语义相似度过滤文档，保留与 query 相关的文档
    输入输出保持一致：输入 query(str), docs(list[str])，输出 list[str]

    :param query: 查询句子
    :param docs: 文档列表（每条为字符串）
    :param threshold: cosine 相似度阈值，低于该值认为无关
    :param use_gpu: 是否使用 GPU
    :param top_k: 最多保留多少篇
    :param use_rerank: 是否启用 cross-encoder rerank
    :return: 相关文档列表
    """
    print("缓存未命中")

    # 选择运行设备
    device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"

    # ===== 粗排（embedding 相似度） =====
    query_emb = _embedder.encode(query, convert_to_tensor=True, device=device)
    docs_emb = _embedder.encode(docs, convert_to_tensor=True, device=device)
    cos_scores = util.cos_sim(query_emb, docs_emb)[0]

    # 初步过滤 + 排序
    candidates = [(doc, float(score)) for doc, score in zip(docs, cos_scores) if score >= threshold]
    candidates = sorted(candidates, key=lambda x: x[1], reverse=True)

    # 只取前 top_k
    candidates = candidates[:top_k] if len(candidates) > top_k else candidates

    # ===== 精排（可选 Cross-Encoder） =====
    if use_rerank and _reranker is not None and len(candidates) > 1:
        pairs = [(query, doc) for doc, _ in candidates]
        rerank_scores = _reranker.predict(pairs)
        candidates = sorted(
            [(doc, float(score)) for (doc, _), score in zip(candidates, rerank_scores)],
            key=lambda x: x[1],
            reverse=True
        )

    # 返回文档文本（保持兼容性）
    relevant_docs = [doc for doc, _ in candidates]
    return relevant_docs


@cache.memoize()
def filter_relevant_docs(query, docs, threshold=0, use_gpu=True):
    """
    根据语义相似度过滤文档，保留与 query 相关的文档

    :param query: 查询句子
    :param docs: 文档列表（每条为字符串）
    :param threshold: cosine 相似度阈值，低于该值认为无关
    :param use_gpu: 是否使用 GPU
    :return: 相关文档列表
    """
    print("缓存未命中")
    # 选择运行设备
    device = 'cuda' if use_gpu else 'cpu'
    # 加载轻量级 SBERT 模型
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device="cpu")

    # 将 query 编码成向量
    query_emb = model.encode(query, convert_to_tensor=True)
    # 将所有文档编码成向量
    docs_emb = model.encode(docs, convert_to_tensor=True)

    # 计算 query 与每条文档的 cosine 相似度
    cos_scores = util.cos_sim(query_emb, docs_emb)[0]

    # 根据相关度给doc排序 并根据阈值过滤文档
    relevant_docs = sorted(
        [(doc, score) for doc, score in zip(docs, cos_scores) if score >= threshold],
        key=lambda x: x[1],  # 按 score 排序
        reverse=True  # 降序
    )

    relevant_docs = [doc for doc, score in relevant_docs]
    return relevant_docs


# 如果第一次使用，需要下载 punkt tokenizer
# nltk.download('punkt')

def extract_most_relevant_sentence(query, docs, use_gpu=True):
    """
    对每条文档找到与 query 最相关的句子

    :param query: 查询句子
    :param docs: 文档列表
    :param use_gpu: 是否使用 GPU
    :return: 列表，每条为 (文档, 最相关句子, 相似度)
    """
    # 选择运行设备
    device = 'cuda' if use_gpu else 'cpu'
    # 加载轻量级 SBERT 模型
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device=device)

    # 将 query 编码成向量
    query_emb = model.encode(query, convert_to_tensor=True)

    results = []

    for doc in docs:
        # 使用 nltk 将文档拆分成句子
        sentences = nltk.sent_tokenize(doc)
        if not sentences:
            continue
        # 将文档的每个句子编码成向量
        sent_emb = model.encode(sentences, convert_to_tensor=True)
        # 计算 query 与每个句子的相似度
        cos_scores = util.cos_sim(query_emb, sent_emb)[0]
        # 找出相似度最高的句子索引
        max_idx = cos_scores.argmax().item()
        # 保存结果：原文档、最相关句子、对应相似度
        results.append((doc, sentences[max_idx], cos_scores[max_idx].item()))

    return results


def Filer():
    query = "Albert Einstein birthplace"
    docs = [
        "Albert Einstein was born in Ulm, Germany.",
        "Princeton University is located in New Jersey.",
        "The Eiffel Tower is in Paris."
    ]

    # 调用过滤函数，设置阈值 0.6
    filtered_docs = filter_relevant_docs(query, docs, threshold=0.6, use_gpu=False)

    print("=== 文档过滤测试 ===")
    print("Query:", query)
    print("过滤后相关文档:")
    for doc in filtered_docs:
        print("-", doc)


def Extract():
    query = "Albert Einstein birthplace"
    docs = [
        "Albert Einstein was born in Ulm, Germany. He studied in Switzerland.",
        "Princeton University is located in New Jersey. It is famous for physics research."
    ]

    # 调用提取函数
    most_relevant_sentences = extract_most_relevant_sentence(query, docs, use_gpu=False)

    print("\n=== 文档内部最相关句子测试 ===")
    for doc, sentence, score in most_relevant_sentences:
        print(f"原文档: {doc}")
        print(f"最相关句子: {sentence}")
        print(f"相似度: {score:.3f}\n")


if __name__ == '__main__':
    Filer()
    # testExtract()
