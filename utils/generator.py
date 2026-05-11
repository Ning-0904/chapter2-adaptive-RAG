# 用于调用API2D + 缓存机制 + 日志
import time

import requests
from config import API2D_URL, HEADERS, MODEL
from utils.cache import get_from_cache, store_in_cache
from utils.logger import Logger

log = Logger(__file__, 'generator.log', to_console=False)
logger = log.get_logger()


def ask_gpt(prompt, role="user", temperature=0):
    # 尝试缓存命中
    cached = get_from_cache(prompt)
    if cached:
        return cached

    payload = {
        "model": MODEL,
        "messages": [{"role": role, "content": prompt}],
        "temperature": temperature,
        "safe_mode": False,
        "max_tokens": 512
    }

    while True:
        try:
            response = requests.post(API2D_URL, headers=HEADERS, json=payload)
            break
        except (requests.exceptions.SSLError, requests.exceptions.ProxyError) as e:
            time.sleep(10)

    try:
        content = response.json()['choices'][0]['message']['content'].strip()
        # 缓存结果
        store_in_cache(prompt, content)
        # 记录日志
        logger.info(prompt + '\n' + content)
        logger.info(content)
        return content
    except Exception as e:
        logger.error(prompt + response.text)
        return "API调用失败"
