import json


def is_valid_json(s: str) -> bool:
    """Return True if the string is valid JSON, and False otherwise."""
    try:
        json.loads(s)
    except ValueError:
        return False
    return True
