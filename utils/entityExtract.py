"""
本脚本用于实体抽取
"""
from diskcache import Cache
from transformers import pipeline

cache = Cache("cache")

# 在模块级别初始化 pipeline，只加载一次
_ner_pipeline = None


def get_ner_pipeline(use_gpu=True):
    """获取或创建 NER pipeline"""
    global _ner_pipeline
    if _ner_pipeline is None:
        device = 0 if use_gpu else -1
        # 只初始化一次
        _ner_pipeline = pipeline("ner", model="dslim/bert-base-NER", device=device,
                                 model_kwargs={"cache_dir": "./model_cache"})
    return _ner_pipeline


@cache.memoize()
def extract_entities(sentence: str, use_gpu=True):
    """
    从输入句子中抽取实体
    :param sentence: 输入文本
    :param use_gpu: 是否使用 GPU (True 为 device=0, False 为 CPU)
    :return: 实体列表，每个元素为 (实体文本, 实体类型)WDW
    """

    device = 0 if use_gpu else -1  # device=0 使用 GPU, -1 使用 CPU
    # 使用轻量 NER 模型：dslim/bert-base-NER (DistilBERT 变体)
    ner_pipeline = get_ner_pipeline(use_gpu)

    # 执行实体识别
    ner_results = ner_pipeline(sentence)

    entities = []
    temp_entity = ""
    temp_label = ""

    # HuggingFace NER 输出的是 B-xxx / I-xxx 标签，需要拼接连续的同类实体
    for item in ner_results:
        word = item['word']
        label = item['entity'].split('-')[-1]  # 去掉 B- / I-
        if item['entity'].startswith('B-'):  # 新实体
            if temp_entity:
                entities.append((temp_entity, temp_label))
            temp_entity = word
            temp_label = label
        elif item['entity'].startswith('I-') and label == temp_label:
            # 连续实体
            if word.startswith("##"):  # subword 处理
                temp_entity += word[2:]
            else:
                temp_entity += " " + word
        else:
            if temp_entity:
                entities.append((temp_entity, temp_label))
            temp_entity = word
            temp_label = label

    # 添加最后一个实体
    if temp_entity:
        entities.append((temp_entity, temp_label))

    return entities


if __name__ == '__main__':
    sentenceExample = ("The Royal Commission into Drug Trafficking (1977–1979) or Woodward Royal Commission was "
                       "a royal commission initiated by the New South Wales Government to investigate drug "
                       "trafficking in New South Wales, Australia, especially links between the New South Wales Police and Mafia, The Honoured Society, is a Calabrian 'Ndrangheta criminal confederation, started in Melbourne and currently active in all of which country?  ")
    entities = extract_entities(sentenceExample)
    print(entities)
    # 输出类似：
    # [('Albert Einstein', 'PER'), ('Ulm', 'LOC'), ('Germany', 'LOC'), ('Princeton University', 'ORG')]
