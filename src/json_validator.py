import json


def is_valid_json(s: str) -> bool:
    """Return True if the string is a valid JSON value or object, and False
    otherwise.
    """
    try:
        json.loads(s)
    except ValueError:
        return False
    return True
