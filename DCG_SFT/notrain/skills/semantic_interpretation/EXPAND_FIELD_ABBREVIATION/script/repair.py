"""针对首次候选中已核实的拼写冲突构造一次纠错请求，按原名位置验收修复。"""

from unicodedata import normalize

from skills._shared.name_translation import _normalized
from src.skill_runtime.core import SkillExecutionError

from .candidates import rank_candidates
from .verification import pinyin_initials


def _feedback(candidate):
    """给出具体错段及其实际拼写，保留原分段以便区分同名片段。"""
    errors = []
    for index, (token, kind, word, status) in enumerate(candidate["segments"]):
        if status != "mismatch":
            continue
        actual = word
        if kind == "pinyin":
            actual = pinyin_initials(normalize("NFKC", word).strip().lower())
        errors.append(
            {
                "segment_index": index,
                "expected": token.upper(),
                "actual": actual.upper(),
                "expansion": word,
            }
        )
    if not errors:
        return None
    return {
        "translation": candidate["translation"],
        "segments": [part[:3] for part in candidate["segments"]],
        "errors": errors,
    }


def _spans(candidate):
    """按归一化后的原名定位每个片段，允许重新分段并区分重复词根。"""
    start = 0
    for token, kind, word, status in candidate["segments"]:
        end = start + len(_normalized(token))
        yield range(start, end), token, kind, word, status
        start = end


def _corrects(item, targets):
    """要求错段全部通过复核，只有原先就要求原样保留的片段允许照抄。"""
    matched, expanded = set(), set()
    for span, token, kind, word, status in _spans(item):
        if status == "mismatch":
            return False
        if status == "match":
            matched.update(span)
            if kind in {"pinyin", "english"} and _normalized(token) != _normalized(
                word
            ):
                expanded.update(span)
    # 逐个对照原候选，不能把多个候选各自修正一部分拼成一次成功。
    for errors in targets:
        if all(
            (matched if kind == "literal" else expanded).issuperset(span)
            for span, kind in errors
        ):
            return True
    return False


def _merge(original, revised, limit):
    """仅接纳没有新冲突且完整覆盖某个原候选全部错段的译名。"""
    targets = []
    for item in original:
        errors = [
            (span, kind)
            for span, _, kind, _, status in _spans(item)
            if status == "mismatch"
        ]
        if errors:
            targets.append(errors)
    accepted = [item for item in revised if _corrects(item, targets)]
    # 首轮无冲突候选优先。修正后的同名译法可替代旧分段，剩余位置保留原候选。
    return rank_candidates(original + accepted, limit)


def repair_once(contract, payload, original, generate):
    """合并所有明确冲突，只请求一次纠错。回复失败或没有改进时使用原候选。"""
    conflicts = [info for item in original if (info := _feedback(item))]
    if not conflicts:
        return original, None

    prompt = (contract.folder / "repair_prompt.md").read_text(encoding="utf-8")
    try:
        observed, revised = generate(
            {**payload, "spelling_conflicts": conflicts},
            f"{contract.body}\n\n{prompt}",
        )
    except SkillExecutionError as exc:
        # 二次请求的错误仅用于审计，不能让已经成功的首次解码丢失。
        return original, {**exc.metadata, "status": "failed", "error": str(exc)}

    merged = _merge(original, revised, payload["max_candidates"])
    return merged, {
        **observed.metadata,
        "status": "applied" if merged != original else "unchanged",
    }
