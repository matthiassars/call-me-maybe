import json


def is_valid_json(s: str) -> bool:
    if not s:
        return False
    try:
        json.loads(s)
    except ValueError:
        return False
    return True
