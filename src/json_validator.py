def is_valid_json_value_prefix(s: str, param_type: str, sep: str) -> bool:
    if not s:
        return True

    match param_type:
        case "string":
            if s[0] != '"':
                return False
            i = 1
            while i < len(s):
                if s[i] == '"':
                    return s[i + 1 :] == "" or s[i + 1 :] == sep
                if s[i] == "\\":
                    if i + 1 >= len(s):
                        return True
                    e = s[i + 1]
                    if e == "u":
                        if any(
                            h.lower() not in "0123456789abcdef"
                            for h in s[i + 2 : i + 6]
                        ):
                            return False
                        i += 6
                    elif e in '"\\/bfnrt':
                        i += 2
                    else:
                        return False
                elif ord(s[i]) < 0x20:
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
                if s[i] not in "0123456789.eE+-" + sep:
                    return False
                if s[i].lower() in ".e":
                    if not s[i - 1].isnumeric():
                        return False
                if s[i] in "+-":
                    if s[i - 1].lower() != "e":
                        return False
                if s[i] == sep:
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
            return ("false" + sep).startswith(s) or ("true" + sep).startswith(
                s
            )

        case _:
            raise ValueError(f"unknown type: {param_type!r}")

    return True


if __name__ == "__main__":
    print(is_valid_json_value_prefix('"qwer', "string", ","))
    print(is_valid_json_value_prefix('"qwer\\', "string", ","))
    print(is_valid_json_value_prefix('"qw\\\\er",', "string", ","))
    print(is_valid_json_value_prefix('"qwer",', "string", ","))
    print(is_valid_json_value_prefix('"\\u003f"', "string", ","))
    print(is_valid_json_value_prefix('"qw\\"er', "string", ","))
    print()
    print(is_valid_json_value_prefix('"qwer"q', "string", ","))
    print(is_valid_json_value_prefix('"qwert\\y', "string", ","))
    print(is_valid_json_value_prefix('"\\u003g"', "string", ","))
    print(is_valid_json_value_prefix('"qwer\\",', "string", ","))
    print()
    print(is_valid_json_value_prefix("1234", "number", ","))
    print(is_valid_json_value_prefix("-1234", "number", ","))
    print(is_valid_json_value_prefix("-12.34", "number", ","))
    print(is_valid_json_value_prefix("-12.34e56", "number", ","))
    print(is_valid_json_value_prefix("-12.34e+56", "number", ","))
    print(is_valid_json_value_prefix("-12.34e-56", "number", ","))
    print(is_valid_json_value_prefix("-12.34e-56,", "number", ","))
    print(is_valid_json_value_prefix("0.12,", "number", ","))
    print(is_valid_json_value_prefix("0e12,", "number", ","))
    print(is_valid_json_value_prefix("-0.5,", "number", ","))
    print(is_valid_json_value_prefix("-0", "number", ","))
    print()
    print(is_valid_json_value_prefix("-12.34e-56, ", "number", ","))
    print(is_valid_json_value_prefix("012.34e-56, ", "number", ","))
    print(is_valid_json_value_prefix("00", "number", ","))
    print(is_valid_json_value_prefix("-01", "number", ","))
    print(is_valid_json_value_prefix("1.,", "number", ","))
    print()
    print(is_valid_json_value_prefix("tru", "boolean", ","))
    print(is_valid_json_value_prefix("false,", "boolean", ","))
    print()
    print(is_valid_json_value_prefix("true ", "boolean", ","))
