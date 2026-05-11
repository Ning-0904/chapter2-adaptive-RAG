import json


def load(data_dir, batch_size):
    with open(data_dir, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data[:batch_size]
