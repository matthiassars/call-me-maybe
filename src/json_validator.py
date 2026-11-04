def is_valid_string_prefix(s: str, param_type: str, sep: str) -> bool:
    match param_type:
        case "string":
            if s[0] != '"':
                return False
            for i in range(1, len(s)):
                if ord(s[i]) < 0x20:
                    return False
                if s[i] == "\\" and i < len(s) - 1:
                    if s[i + 1] not in '"\\/bfnrtu':
                        return False
                    if s[i : i + 2] == "\\u":
                        if any(
                            not 0 <= int(x, 16) < 16 for x in s[i + 2 : i + 6]
                        ):
                            return False
                if s[i] == '"' and s[i - 1] != "\\":
                    if i < len(s) - 1 and s[i + 1] != sep:
                        return False
                    if i < len(s) - 2:
                        return False

        case "number":
            if s[0] not in "0123456789-":
                return False
            if s[0] == "0":
                if len(s) > 1 and s[1] != sep:
                    return False
                if len(s) > 2:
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

    return True


if __name__ == "__main__":
    print(is_valid_string_prefix('"qwer', "string", ","))
    print(is_valid_string_prefix('"qwer\\', "string", ","))
    print(is_valid_string_prefix('"qwer",', "string", ","))
    print()
    print(is_valid_string_prefix('"qwer"q', "string", ","))
    print(is_valid_string_prefix('"qwer\\a', "string", ","))
    print()
    print(is_valid_string_prefix("1234", "number", ","))
    print(is_valid_string_prefix("-1234", "number", ","))
    print(is_valid_string_prefix("-12.34", "number", ","))
    print(is_valid_string_prefix("-12.34e56", "number", ","))
    print(is_valid_string_prefix("-12.34e+56", "number", ","))
    print(is_valid_string_prefix("-12.34e-56", "number", ","))
    print(is_valid_string_prefix("-12.34e-56,", "number", ","))
    print()
    print(is_valid_string_prefix("-12.34e-56, ", "number", ","))
    print(is_valid_string_prefix("012.34e-56, ", "number", ","))
    print(is_valid_string_prefix("00", "number", ","))
