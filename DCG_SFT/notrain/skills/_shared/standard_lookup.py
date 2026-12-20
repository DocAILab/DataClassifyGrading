"""只读核验标准来源，拆分标准正文，并为主检索与独立取证提供字面及近似线索。"""

from collections.abc import Mapping
from difflib import SequenceMatcher
import json
import re
import unicodedata

from src.config import load_config
from src.data.finance import LEVEL_CODES, PATH_FIELDS
from src.skill_runtime.core import Observation, SkillExecutionError


def _sources(catalog):
    """整份语料与目录逐项一致后才接受外部 ID。任一不一致时统一退回路径引用。"""
    try:
        path = load_config().data_dir / "DCG_FIN_CORPUS.json"
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
        sources = {}
        seen = set()
        for row in rows:
            parts = [row[key] for key in PATH_FIELDS]
            category = "finance:" + "/".join(parts)
            entry = catalog.frozen_entry(category)
            uid, source = row["id"], row["reference_standard"]
            # 等级只在内部用于版本核对；对外视图严格限定在来源、路径及标准正文。
            if (
                row["dataset"] != "DCG_FIN" or category in sources
                or not isinstance(uid, str) or not uid.strip() or uid in seen
                or not isinstance(source, str) or not source.strip()
                or parts != entry["path"]
                or row["data_description_and_example"] != entry["description"]
                or LEVEL_CODES[row["sensitivity_level"]] != entry["grading_level"]
            ):
                return {}
            seen.add(uid)
            sources[category] = {"standard_id": uid, "source": source}
        if set(sources) == {row["category"] for row in catalog.labels()}:
            return sources
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        # 未配套外部语料时，冻结目录仍能独立提供正文与叶类标签。
        pass
    return {}


def _split(text):
    """只拆分明确的“如”列举句，保留连续原文。范围说明中的“包括”仍属定义。"""
    marker = re.search(r"[，。；](?:例如|比如|如)[：:]?", text)
    if not marker:
        return text, []
    definition = text[:marker.start()].strip()
    tail = text[marker.end():]
    # 只切分单句枚举，遇到复杂多句保留原文，避免把限定条件误判为实例。
    if any(mark in tail.rstrip("。") for mark in "。；"):
        return text, []
    examples = re.sub(r"等(?:信息|数据)?[。.]?$", "", tail).rstrip("。.")
    return definition, [v.strip() for v in examples.split("、") if v.strip()]


def standard_rows(catalog, candidates=None):
    """按目录短编号或本次候选顺序提供无等级的标准视图，严禁按语料行号配对。"""
    if catalog is None:
        raise SkillExecutionError("缺少标准目录")
    sources = _sources(catalog)
    ids = (sorted(item["category"] for item in catalog.labels()) if candidates is None
           else [item["category"] for item in candidates])
    fallback = {"standard_id": None, "source": "冻结目录，原始标准 ID 不可核验"}
    rows = []
    for key, item in zip(ids, catalog.option_details(ids)):
        definition, examples = _split(item["description"])
        rows.append({**item, **sources.get(key, fallback),
                     "definition": definition, "examples": examples})
    return rows


def _tokens(value):
    """只取证据值，拆分驼峰和分隔符。忽略通用词、单字符和数字编号。"""
    if isinstance(value, Mapping):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _tokens(item)
    elif isinstance(value, str):
        text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", unicodedata.normalize("NFKC", value))
        for term in re.findall(r"[a-z]+|[\u3400-\u9fff]+", text.casefold()):
            if len(term) > 1 and term not in {"id", "no", "数据", "信息", "其他", "字段", "业务"}:
                yield term


def _fragments(row):
    """保留每处文字所在位置，去除定义中通用的连接词，便于比较词元。"""
    yield "叶类", row["label"].split(" > ")[-1]
    for term in re.split("[、，。；]|包括|以及|用于", row["definition"]):
        if term:
            yield "定义", term
    for example in row["examples"]:
        yield "实例", example


def _clues(row, tokens, fuzzy):
    """计算可追溯的字面命中或近似拼写；不把相同片段再算成模糊命中。"""
    hits = []
    for position, fragment in _fragments(row):
        target = unicodedata.normalize("NFKC", fragment).casefold()
        for word in tokens:
            if not fuzzy:
                # 长汉语短句可能含有完整实例，反向包含仅接受完整的标准短语。
                if word not in target and not (len(target) >= 2 and target in word):
                    continue
                kind = "完整" if word == target else "部分"
                hits.append(f"{position}「{fragment}」与「{word}」{kind}重合")
            elif word not in target and target not in word and min(len(word), len(target)) >= 2:
                if min(len(word), len(target)) / max(len(word), len(target)) < 0.5:
                    continue
                diff = SequenceMatcher(None, word, target, autojunk=False)
                if diff.ratio() < 0.65:
                    continue
                common = [word[i:i+n] for i, _, n in diff.get_matching_blocks() if n]
                if sum(map(len, common)) < 2:
                    continue
                hits.append(f"弱线索：{word} ≈ {position}「{fragment}」，重合「{'、'.join(common)}」")
    return list(dict.fromkeys(hits))


def ranking_options(catalog, field_name, query):
    """首轮排序覆盖全目录，展示原文、明确实例与词语线索，不附加级别或外部 ID。"""
    tokens = list(dict.fromkeys(_tokens([field_name, query])))
    options = []
    for row in standard_rows(catalog):
        option = {key: row[key] for key in ("option_id", "label", "description", "definition", "examples")}
        option["lexical_hits"] = _clues(row, tokens, False)[:4]
        option["fuzzy_hits"] = _clues(row, tokens, True)[:2]
        options.append(option)
    return options


def _result(contract, summary, rows):
    """将独立证据交给现有文本接口，不变更原候选或上游事实。"""
    text = summary + "\n" + json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    return Observation(contract.name, "success", summary, {contract.produces[0]: text})


def inventory(context, inputs, contract):
    """完整枚举冻结目录，公布路径、来源与可核验的外部 ID。"""
    rows = standard_rows(context.category_catalog)
    entries = [{k: row[k] for k in ("label", "standard_id", "source")} for row in rows]
    return _result(contract, f"{inputs['domain']} 标准目录共 {len(rows)} 个叶类", entries)


def word_search(context, inputs, contract, *, fuzzy):
    """在全目录查原始字段名，并明确每条命中与正式候选的关系。"""
    tokens = list(dict.fromkeys(_tokens(inputs["field_name"])))
    labels = {row["label"] for row in inputs["standard_candidates"]}
    results = []
    for row in standard_rows(context.category_catalog):
        hits = _clues(row, tokens, fuzzy)
        if hits:
            item = {k: row[k] for k in ("label", "standard_id", "source")}
            results.append({**item, "in_candidates": row["label"] in labels, "hits": hits})
    kind = "近似拼写（弱线索）" if fuzzy else "字面匹配"
    summary = f"{kind}命中 {len(results)} 个叶类" if results else f"{kind}未命中"
    return _result(contract, summary, results)
