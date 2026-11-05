import json

from .function_definition import TypeSpec


def is_valid_json_value_prefix(
    s: str, param_type: TypeSpec, closing_ch: str
) -> bool:
    if not s:
        return False

    match param_type.type:
        case "string":
            if s[0] != '"':
                return False
            i = 1
            while i < len(s):
                if s[i] == '"':
                    return s[i + 1 :] == "" or s[i + 1 :] == closing_ch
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

        case "number":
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

        case "boolean":
            return ("false" + closing_ch).startswith(s) or (
                "true" + closing_ch
            ).startswith(s)

        case _:
            raise ValueError(f"unknown type: {param_type.type!r}")

    return True


def is_valid_json_value(s: str, closing_ch: str) -> bool:
    if not s or s[-1] != closing_ch:
        return False

    try:
        json.loads(s[:-1])
    except ValueError:
        return False
    return True


if __name__ == "__main__":
    param_type = TypeSpec(type="string")
    print(is_valid_json_value_prefix('"qwer', param_type, ","))
    print(is_valid_json_value_prefix('"qwer\\', param_type, ","))
    print(is_valid_json_value_prefix('"qw\\\\er",', param_type, ","))
    print(is_valid_json_value_prefix('"qwer",', param_type, ","))
    print(is_valid_json_value_prefix('"qw\\"er', param_type, ","))
    print(is_valid_json_value_prefix('"qwer\\",', param_type, ","))
    print()
    print(is_valid_json_value_prefix('"qwert\\y', param_type, ","))
    print(is_valid_json_value_prefix('"qwert",,', param_type, ","))
    print(is_valid_json_value_prefix('"qwer"q', param_type, ","))
    print()
    param_type = TypeSpec(type="number")
    print(is_valid_json_value_prefix("-1234", param_type, ","))
    print(is_valid_json_value_prefix("-12.34", param_type, ","))
    print(is_valid_json_value_prefix("-12.34e56", param_type, ","))
    print(is_valid_json_value_prefix("-12.34e+56", param_type, ","))
    print(is_valid_json_value_prefix("-12.34e-56", param_type, ","))
    print(is_valid_json_value_prefix("-12.34e-56,", param_type, ","))
    print(is_valid_json_value_prefix("0.12,", param_type, ","))
    print(is_valid_json_value_prefix("0e12,", param_type, ","))
    print(is_valid_json_value_prefix("-0.5,", param_type, ","))
    print(is_valid_json_value_prefix("-0", param_type, ","))
    print(is_valid_json_value_prefix("12e34,", param_type, ","))
    print(is_valid_json_value_prefix("12e034,", param_type, ","))
    print()
    print(is_valid_json_value_prefix("-12.34e-56, ", param_type, ","))
    print(is_valid_json_value_prefix("012.34e-56, ", param_type, ","))
    print(is_valid_json_value_prefix("00", param_type, ","))
    print(is_valid_json_value_prefix("-01", param_type, ","))
    print(is_valid_json_value_prefix("1.,", param_type, ","))
    print()
    param_type = TypeSpec(type="boolean")
    print(is_valid_json_value_prefix("tru", param_type, ","))
    print(is_valid_json_value_prefix("false,", param_type, ","))
    print()
    print(is_valid_json_value_prefix("true ", param_type, ","))
