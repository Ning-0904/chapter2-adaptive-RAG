"""
本文件用于获取某个实体在某一时间段内在维基百科上的访问次数
"""
import time
import urllib

from diskcache import Cache

import requests

cache = Cache("cache")

ERROR_CODE = 'Error 404'


# 首先用原entity查询 查询不到查询real_entity
@cache.memoize()
def get_wikipedia_pageviews(entity: str, start="20180101", end="20190101") -> dict:
    """
    获取某个实体在维基百科上的访问次数总和（自定义时间段）
    :param entity: 实体名称（维基百科页面标题，如 "Albert Einstein"）
    :param start: 起始日期 YYYYMMDD
    :param end:   结束日期 YYYYMMDD
    :return: {entity: total_views}
    """
    if entity is None:
        return {entity: None}
    normalized_entity = normalize_title(entity)
    article = normalized_entity.replace(" ", "_")

    # 2. 拼接 Wikimedia Page views API URL
    url = (
        f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"en.wikipedia.org/all-access/user/{article}/daily/{start}/{end}"
    )

    # 3. 必须带 User-Agent，否则容易 403
    headers = {"User-Agent": "MyResearchBot/1.0 (your_email@example.com)"}

    # 4. 请求 API
    while True:
        try:
            resp = requests.get(url, headers=headers)
            break
        except requests.exceptions.ReadTimeout:
            time.sleep(10)
    if resp.status_code != 200:
        return {entity: f"Error {resp.status_code}"}

    # 5. 累加访问量
    data = resp.json().get("items", [])
    total_views = sum(item["views"] for item in data)

    return {entity: total_views}


@cache.memoize()
def get_wikipedia_title(entity: str):
    print("缓存未命中")
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "search",
        "srsearch": entity,
        "format": "json"
    }
    headers = {"User-Agent": "MyWikiClient/1.0 (contact@example.com)"}

    try:
        response = requests.get(url, params=params, headers=headers, timeout=10)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print("HTTP error:", e)
        return None

    try:
        data = response.json()
    except Exception as e:
        print("JSON decode error:", e, response.text[:200])
        return None

    # 返回搜索结果的第一个标题
    if data.get("query", {}).get("search"):
        return data["query"]["search"][0]["title"]

    return None


def normalize_title(title: str) -> str:
    title = title.strip()
    return urllib.parse.quote(title, safe='')


def get_wiki_views(entity: str):
    # 1. 先查询 pageviews，如果缓存命中，直接返回
    pageViews = get_wikipedia_pageviews(entity)

    # 2. 如果返回的是 "Error 404"（意味着没有命中有效的实体），进行 fallback
    if pageViews.get(entity) == 'Error 404':
        # 通过 get_wikipedia_title 获取真实的实体名
        real_entity = get_wikipedia_title(entity)

        # 3. 如果 fallback 成功，重新查询该真实实体的访问量
        if real_entity is not None:
            pageViews = get_wikipedia_pageviews(real_entity)
        else:
            # 4. 如果没有找到 real_entity，返回 0（没有访问量）
            return {entity: 0}

    # 5. 返回最终的访问量（可能来自缓存或真实查询）
    return pageViews


def main():
    entity = "Modern Norwegian"
    print(get_wiki_views(entity))
    real_entity = get_wikipedia_title(entity)
    print(real_entity)
    print(get_wikipedia_pageviews(real_entity))


if __name__ == '__main__':
    main()
