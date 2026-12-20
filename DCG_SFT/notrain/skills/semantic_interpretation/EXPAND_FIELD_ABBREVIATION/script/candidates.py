"""按本次实际可见的名称复核候选。只检验可计算的对应关系，语境选择留给字段解释。"""

from skills._shared.name_translation import _normalized, _valid_translation
from src.skill_runtime.core import SkillExecutionError

from .verification import verify_segment, written_word


def _check_candidate(item, names):
    """核对译名、引用和有序片段，不能用库表或邻居中的字母冒充目标列缩写。"""
    source = names["field_name"]
    if not isinstance(item, dict) or set(item) != {
        "translation",
        "explanation",
        "segments",
        "evidence",
    }:
        raise SkillExecutionError("候选须包含译名、解释、片段与引用")
    guess = {k: item[k] for k in ("translation", "explanation")}
    if not _valid_translation(guess, source):
        raise SkillExecutionError("候选须给出独立的中文译名与解释")

    visible = set(names.get("neighbor_names", []))
    visible.update(names[k] for k in ("database_name", "table_name") if k in names)
    citations = item["evidence"]
    if not isinstance(citations, list) or not all(
        isinstance(name, str) and name in visible for name in citations
    ):
        raise SkillExecutionError("候选引用了不可见的库表或邻居名称")

    parts = item["segments"]
    if not isinstance(parts, list) or not parts:
        raise SkillExecutionError("候选缺少可核验的名称片段")
    verified = []
    for part in parts:
        if not (
            isinstance(part, list)
            and len(part) == 3
            and all(isinstance(s, str) and s.strip() for s in part)
        ):
            raise SkillExecutionError("片段须为原文、编码方式、展开词三个非空字符串")
        token, kind, word = (s.strip() for s in part)
        kind = kind.lower()
        # 有的回复把分隔符单列出来，只有原名中真实存在的分隔符可以略过。
        if not _normalized(token):
            if token in source:
                continue
            raise SkillExecutionError("片段对应的分隔符并未出现在原名中")
        # 未识别的标签只表示未核实，永远不采用模型自报的匹配状态。
        if kind not in {"pinyin", "english", "literal"}:
            kind = "unknown"
        if kind == "pinyin":
            word = written_word(word, guess["translation"])
        status = verify_segment(token, word, kind)
        # 防止拼音核对用了正确展开词，中文译名却换成了完全不同的词。
        if (
            kind == "pinyin"
            and status == "match"
            and _normalized(word) not in _normalized(guess["translation"])
        ):
            status = "unverified"
        verified.append([token, kind, word, status])

    # 原名中未解码的修饰和编号也须显式保留，不能靠删掉不匹配字母获得通过。
    if not verified or _normalized("".join(p[0] for p in verified)) != _normalized(
        source
    ):
        raise SkillExecutionError("片段无法按原顺序还原目标字段")
    return {**guess, "segments": verified, "evidence": citations}


def _conflict(item):
    """拼写不符只降低优先级。不能确定的英文缩写或多音字保留模型原有排序。"""
    return any(p[3] == "mismatch" for p in item["segments"])


def check_candidates(data, names, limit):
    """逐项核验，跳过无法定位的备选；全部无效时拒绝写入字段状态。"""
    if not isinstance(data, dict) or set(data) != {"candidates"}:
        raise SkillExecutionError("缩写解码须返回 candidates")
    items = data["candidates"]
    if not isinstance(items, list) or not 1 <= len(items) <= limit:
        raise SkillExecutionError(f"缩写候选须为 1 至 {limit} 个")
    checked = []
    errors = []
    for item in items:
        try:
            checked.append(_check_candidate(item, names))
        except SkillExecutionError as exc:
            errors.append(str(exc))
    if not checked:
        raise SkillExecutionError("缩写候选全部无效，" + "、".join(errors))
    return rank_candidates(checked, limit)


def rank_candidates(checked, limit):
    """按冲突情况稳定排序，同一译名优先保留无冲突版本，再限制最终数量。"""
    distinct = {}
    for item in sorted(checked, key=_conflict):
        distinct.setdefault(_normalized(item["translation"]), item)
    return list(distinct.values())[:limit]


def summarize(checked):
    """将首选依据和仍有可能的歧义交给后续步骤，拼写冲突不伪装成确认结论。"""
    best = checked[0]
    notes = [best["explanation"].strip()]
    # 确切对应的词根也随解释传给下一步，避免只转交一个笼统的核验结论。
    spelling = [
        f"{token}→{word}"
        for token, kind, word, status in best["segments"]
        if kind == "pinyin" and status == "match"
    ]
    if spelling:
        notes.append("拼音首字母可对应 " + "、".join(spelling) + "。")
    if _conflict(best):
        conflicts = "、".join(
            f"{token} 与 {word}"
            for token, _, word, status in best["segments"]
            if status == "mismatch"
        )
        # 冲突时不再把模型为错误词义写的论据传到下一步。
        notes[0] = f"拼写核验有冲突，{conflicts} 不对应。请从原名和可见语境独立重译。"
    elif any(p[3] == "unverified" for p in best["segments"]):
        notes.append("部分片段无法由拼写独立确认。")
    elif not spelling:
        notes.append("片段拼写可对应，具体含义仍需结合语境。")
    alternatives = [i["translation"] for i in checked[1:] if not _conflict(i)]
    if alternatives:
        notes.append("仍待区分的备选为“" + "”、“".join(alternatives) + "”。")
    return best["translation"], " ".join(notes)
