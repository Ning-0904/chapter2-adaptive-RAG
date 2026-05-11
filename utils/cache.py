# 使用diskcache模块缓存 API 调用结果
import hashlib
from diskcache import Cache
import os

cache = Cache(directory='cache_storage')


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode('utf-8')).hexdigest()


def get_from_cache(prompt: str):
    key = prompt_hash(prompt)
    return cache.get(key, default=None)


def store_in_cache(prompt: str, response: str):
    key = prompt_hash(prompt)
    cache.set(key, response)
