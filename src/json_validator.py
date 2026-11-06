import json


def is_valid_json_string_prefix(s: str) -> bool:
    if s[0] != '"':
        return False
    i = 1
    while i < len(s):
        if s[i] == '"':
            return i == len(s) - 1
        elif ord(s[i]) < 0x20:
            return False
        elif s[i] == "\\":
            if i + 1 >= len(s):
                return True
            if s[i + 1] in '"\\/bfnrt':
                i += 2
            # elif s[i + 1] == "u":
            #     if any(
            #         h.lower() not in "0123456789abcdef"
            #         for h in s[i + 2 : i + 6]
            #     ):
            #         return False
            #     i += 6
            else:
                return False
        else:
            i += 1
    return True


def is_valid_json_number_prefix(s: str, closing_ch: str) -> bool:
    if s[0] not in "0123456789-":
        return False
    if s[0] == "0":
        if len(s) > 1 and s[1].isnumeric():
            return False
    if len(s) > 2 and s[:2] == "-0" and s[2].isnumeric():
        return False
    for i in range(1, len(s)):
        if s[i] not in "0123456789.eE+-" + closing_ch:
            return False
        if s[i].lower() in ".e":
            if not s[i - 1].isnumeric():
                return False
        if s[i] in "+-":
            if s[i - 1].lower() != "e":
                return False
        if s[i] == closing_ch:
            if i < len(s) - 1:
                return False
            if not s[i - 1].isnumeric():
                return False
    if s.count(".") > 1 or s.lower().count("e") > 1:
        return False
    if s.count(".") == 1 and s.lower().count("e") == 1:
        if s.index(".") > s.lower().index("e"):
            return False
    return True


def is_valid_json_value(s: str, closing_ch: str = "") -> bool:
    if not s or not s.endswith(closing_ch):
        return False

    try:
        json.loads(s[: (len(s) - len(closing_ch))])
    except ValueError:
        return False
    return True


if __name__ == "__main__":
    print(is_valid_json_string_prefix('"qwer'))
    print(is_valid_json_string_prefix('"qwer\\'))
    print(is_valid_json_string_prefix('"qw\\\\er"'))
    print(is_valid_json_string_prefix('"qwer"'))
    print(is_valid_json_string_prefix('"qw\\"er'))
    print(is_valid_json_string_prefix('"qwer\\"'))
    print(is_valid_json_string_prefix('"🙂"'))
    print()
    print(is_valid_json_string_prefix('"qwert\\y'))
    print(is_valid_json_string_prefix('"qwert",,'))
    print(is_valid_json_string_prefix('"qwer"q'))
    print(is_valid_json_string_prefix('"qw\ner"'))
    print()
    print(is_valid_json_number_prefix("-1234", ","))
    print(is_valid_json_number_prefix("-12.34", ","))
    print(is_valid_json_number_prefix("-12.34e56", ","))
    print(is_valid_json_number_prefix("-12.34e+56", ","))
    print(is_valid_json_number_prefix("-12.34e-56", ","))
    print(is_valid_json_number_prefix("-12.34e-56,", ","))
    print(is_valid_json_number_prefix("0.12,", ","))
    print(is_valid_json_number_prefix("0e12,", ","))
    print(is_valid_json_number_prefix("-0.5,", ","))
    print(is_valid_json_number_prefix("-0", ","))
    print(is_valid_json_number_prefix("12e34,", ","))
    print(is_valid_json_number_prefix("12e034,", ","))
    print()
    print(is_valid_json_number_prefix("-12.34e-56, ", ","))
    print(is_valid_json_number_prefix("012.34e-56, ", ","))
    print(is_valid_json_number_prefix("00", ","))
    print(is_valid_json_number_prefix("-01", ","))
    print(is_valid_json_number_prefix("1.,", ","))
    print()
