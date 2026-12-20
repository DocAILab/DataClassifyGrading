"""复核缩写片段的拼写对应关系。字母吻合只能支持解码，不能决定业务词义。"""

import re
from unicodedata import normalize

from pypinyin import Style, lazy_pinyin, pinyin


def written_word(expansion: str, translation: str) -> str:
    """模型偶尔返回拉丁拼音。仅在译名中能逐音定位时还原汉字，避免相信自报读音。"""
    if not re.fullmatch(r"[a-zA-ZüÜvV' -]+", expansion):
        return expansion
    spelling = re.sub(r"[' -]", "", expansion.lower()).replace("ü", "v")
    for phrase in re.findall(r"[\u3400-\u9fff]+", translation):
        syllables = lazy_pinyin(phrase, errors=lambda s: ["?"] * len(s))
        # 从完整音节边界开始匹配，不能只对模型给出的拉丁文本取首字母。
        for start in range(len(syllables)):
            text = ""
            for end in range(start, len(syllables)):
                text += syllables[end]
                if text == spelling:
                    return phrase[start : end + 1]
                if not spelling.startswith(text):
                    break
    return expansion


def pinyin_initials(expansion: str) -> str:
    """为拼写核验和纠错反馈计算同一套词组首字母。"""
    # 未知汉字、夹杂字母或符号时不能跳过相关字符，否则会造成假匹配。
    readings = pinyin(
        expansion, style=Style.FIRST_LETTER, errors=lambda s: ["?"] * len(s)
    )
    return "".join(item[0] for item in readings)


def _check_pinyin(token: str, expansion: str) -> str:
    """优先使用词组读音。仅靠单字的其他读音才成立时，留给后续语义判断。"""
    if not re.fullmatch("[a-z]+", token):
        return "unverified"
    initials = pinyin_initials(expansion)
    if "?" in initials or len(initials) != len(expansion):
        return "unverified"
    if token == initials:
        return "match"
    if len(token) != len(initials):
        return "mismatch"

    # 只复查词组里不吻合的位置，避免枚举多个多音字的全部读音组合。
    for letter, initial, char in zip(token, initials, expansion):
        if (
            letter != initial
            and letter not in pinyin(char, style=Style.FIRST_LETTER, heteronym=True)[0]
        ):
            return "mismatch"
    return "unverified"


def _check_english(token: str, expansion: str) -> str:
    """认可全词、多词首字母和常见缩写形式，其他英文缩略方式保留为未核实。"""
    if not re.fullmatch("[a-z]+", token) or not re.fullmatch(
        "[a-z]+(?:[ _-]+[a-z]+)*", expansion
    ):
        return "unverified"
    words = re.split("[ _-]+", expansion)
    if token == "".join(words):
        return "match"
    if len(words) > 1:
        return "match" if token == "".join(word[0] for word in words) else "unverified"
    # 单个字母通常不能说明具体展开。单词可采用前缀或保留首字母、去掉后续元音。
    skeleton = expansion[0] + re.sub("[aeiou]", "", expansion[1:])
    if len(token) >= 2 and (expansion.startswith(token) or token == skeleton):
        return "match"
    return "unverified"


def verify_segment(token: str, expansion: str, kind: str) -> str:
    """核对单个片段，返回 match、mismatch 或 unverified，不依赖领域和业务词表。"""
    if not all(isinstance(x, str) and x.strip() for x in (token, expansion, kind)):
        return "unverified"
    token, expansion = (
        normalize("NFKC", x).strip().lower() for x in (token, expansion)
    )
    if kind == "pinyin":
        return _check_pinyin(token, expansion)
    if kind == "english":
        return _check_english(token, expansion)
    if kind == "literal":
        return "match" if token == expansion else "mismatch"
    return "unverified"
