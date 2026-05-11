# API配置文件，统一管理密钥、模型、API URL
import os

from diskcache import Cache

ROOT_PATH = os.path.dirname(os.path.abspath(__file__))
API2D_URL = "https://openai.api2d.net/v1/chat/completions"
API2D_KEY = "fk233079-jF37xp029hMq9PqcVLCr0wHug47tO5D1"  # 替换为你自己的Key
MODEL = "gpt-3.5-turbo"

HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {API2D_KEY}"
}

RETRIEVE_THRESHOLD = 100_000
cache = Cache("cache")
