import json


def is_valid_json_value(s: str, closing_ch: str = "") -> bool:
    if not s or not s.endswith(closing_ch):
        return False

    try:
        json.loads(s[: (len(s) - len(closing_ch))])
    except ValueError:
        return False
    return True
