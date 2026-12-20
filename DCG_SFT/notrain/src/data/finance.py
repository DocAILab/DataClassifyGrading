"""加载金融 Val422 验证集和行业标准，分别提供推理上下文与离线评估答案。"""

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path

from src.config import DEFAULT_CONFIG, load_config
from src.skill_runtime.category_catalog import CategoryCatalog
from src.skill_runtime.context import MetadataRecord, SkillContext
from src.skill_runtime.metadata import PoolMetadata
from src.state import InferenceState


# 随项目发布的数据位置；实际加载目录可在 config.yaml 或 data_dir 参数中覆盖。
DATA_DIR = DEFAULT_CONFIG.parent / "data"
PATH_FIELDS = ("category_root_level", "category_branch_level", "category_leaf_level")
# 金融标准使用中文等级名，推理 Skill 输出历史金融目录约定的 L1、L2、L3。
LEVEL_CODES = {"常规一般数据": "L1", "敏感一般数据": "L2", "重要数据": "L3"}


@dataclass
class FinanceVal:
    """保存原顺序的待推理字段、共享查询资源，以及仅供评分使用的 UUID 到答案映射。"""

    records: tuple[MetadataRecord, ...]
    metadata_lookup: PoolMetadata
    category_catalog: CategoryCatalog
    answers_by_id: dict[str, dict[str, str]]

    def context_for(
        self,
        record: MetadataRecord,
        *,
        state: InferenceState | None = None,
        generate: Callable | None = None,
    ) -> SkillContext:
        """把字段、运行状态和数据查询资源绑定在一起，供本次推理的所有阶段使用。"""
        return SkillContext(
            record=record,
            metadata_lookup=self.metadata_lookup,
            state=state,
            category_catalog=self.category_catalog,
            generate=generate,
        )


def _read_rows(path: Path, expected: int) -> list[dict]:
    """读取固定版本的 UTF-8 JSON 数组，及早发现文件放错、样本缺失或行格式有误。"""
    rows = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(rows, list)
        or len(rows) != expected
        or not all(isinstance(row, dict) for row in rows)
    ):
        raise ValueError(f"{path.name} 应包含 {expected} 条 JSON 对象")
    return rows


def _category_path(row: dict) -> list[str]:
    """按根类、分支、叶类的固定顺序读取路径，避免仅凭同名叶类连接标准。"""
    path = [row[key] for key in PATH_FIELDS]
    if not all(isinstance(part, str) and part.strip() for part in path):
        raise ValueError(f"金融标准类别路径不完整：{path!r}")
    return path


def _category_id(path: list[str]) -> str:
    """把完整路径转换为 F66 使用的金融类别键，供候选选择和评估共用。"""
    return "finance:" + "/".join(path)


def _grade_code(level_name: str) -> str:
    """把金融数据中的中文等级名转换为推理结果使用的等级代码。"""
    try:
        return LEVEL_CODES[level_name]
    except KeyError as exc:
        raise ValueError(f"无法识别金融标准等级：{level_name!r}") from exc


def _load_catalog(path: Path) -> CategoryCatalog:
    """从完整的 12 项行业标准建立检索目录，包括本次验证集没有覆盖的类别。"""
    entries = {}
    for row in _read_rows(path, expected=12):
        if row["dataset"] != "DCG_FIN":
            raise ValueError(f"{path.name} 包含非金融标准条目")
        parts = _category_path(row)
        category = _category_id(parts)
        if category in entries:
            raise ValueError(f"金融标准中存在重复类别：{category}")
        # 目录的描述取自独立标准库，单条验证样本携带的答案说明不会进入目录。
        entries[category] = {
            "name": parts[-1],
            "path": parts,
            "description": row["data_description_and_example"],
            "grading_level": _grade_code(row["sensitivity_level"]),
        }
    return CategoryCatalog(entries)


def load_finance_val(data_dir: Path | str | None = None) -> FinanceVal:
    """从 framework/data 加载正式 Val422，保留文件顺序、原字段名和原始样本 UUID。"""
    folder = load_config().data_dir if data_dir is None else Path(data_dir)
    catalog = _load_catalog(folder / "DCG_FIN_CORPUS.json")
    rows = _read_rows(folder / "DCG_FIN_VAL.json", expected=422)
    records = []
    public_rows = []
    answers = {}
    for row in rows:
        source_id, domain, metadata = row["id"], row["domain"], row["metadata"]
        if domain != "finance":
            raise ValueError(f"样本 {source_id} 的领域不是 finance")

        # 初始记录只提供领域、字段名与内部查询 ID；其余字段信息由元数据 Skill 按需获取。
        records.append(MetadataRecord(domain, metadata["field_name"], source_id))
        public_rows.append({"id": source_id, "domain": domain, "metadata": metadata})

        # 真值仅保存在评分表中，按 UUID 关联，并检查样本等级与对应金融标准一致。
        category = _category_id(_category_path(row["classification"]))
        level = _grade_code(row["grading"]["sensitivity_level"])
        if catalog.frozen_entry(category)["grading_level"] != level:
            raise ValueError(f"样本 {source_id} 的参考等级与类别标准不一致")
        answers[source_id] = {"category": category, "grading_level": level}

    # 复用 Skill 的元数据索引检查 UUID 唯一性，并统一处理空字符串、NONE 和同表查询边界。
    return FinanceVal(tuple(records), PoolMetadata(public_rows), catalog, answers)
