"""管理冻结的分类目录，为候选检索、类别选择和最终分级提供不同的条目视图。"""

from __future__ import annotations

from typing import Any, Mapping, Sequence


class CategoryCatalog:
    """保存标准条目，并在模型使用的短编号与数据集的类别标识之间转换。"""

    def __init__(self, registry_entries: Mapping[str, Mapping[str, Any]]) -> None:
        """按类别标识排序后分配稳定的短编号，输入映射的迭代顺序不会改变编号。"""
        self._entries = {
            str(key): dict(value) for key, value in registry_entries.items()
        }
        if not self._entries:
            raise ValueError("category registry is empty")
        # 短编号按内部标识排序生成；外部目录即使改变行序，模型仍看到相同编号。
        width = max(3, len(str(len(self._entries))))
        self._option_to_category = {
            f"C{index:0{width}d}": category
            for index, category in enumerate(sorted(self._entries), start=1)
        }
        self._category_to_option = {
            category: option_id
            for option_id, category in self._option_to_category.items()
        }

    def selection_options(self) -> list[dict[str, str]]:
        """为首轮检索返回全部候选的短编号和类别路径。"""

        labels = {entry["category"]: entry["label"] for entry in self.labels()}
        return [
            {"option_id": option_id, "label": labels[category]}
            for option_id, category in self._option_to_category.items()
        ]

    def resolve_option_ids(self, option_ids: Sequence[str], k: int) -> tuple[str, ...]:
        """校验短编号的个数、有效性和唯一性，按模型给出的顺序还原类别标识。"""

        if k < 1 or k > len(self._entries):
            raise ValueError("top_k must be between 1 and registry size")
        if not isinstance(option_ids, (list, tuple)) or len(option_ids) != k:
            raise ValueError(f"top_k result must contain exactly {k} option IDs")
        if any(
            not isinstance(item, str) or item not in self._option_to_category
            for item in option_ids
        ):
            raise ValueError("top_k result contains an unknown option ID")
        if len(set(option_ids)) != len(option_ids):
            raise ValueError("top_k result contains duplicate option IDs")
        return tuple(self._option_to_category[item] for item in option_ids)

    def option_details(self, ids: Sequence[str]) -> list[dict[str, str]]:
        """为已入选的类别附上标准描述，供后续比较与单选。"""

        return [
            {
                "option_id": self._category_to_option[item["category"]],
                "label": item["label"],
                "description": item["description"],
            }
            for item in self.details(ids)
        ]

    def labels(self) -> list[dict[str, str]]:
        """优先拼接标准路径；条目缺少路径时，从标签、标识或名称取得显示文字。"""
        result: list[dict[str, str]] = []
        for category, entry in self._entries.items():
            # 有层级路径时展示完整路径，避免不同分支中的同名叶类混淆。
            path = entry.get("path")
            if isinstance(path, (list, tuple)) and path:
                label = " > ".join(str(part) for part in path)
            else:
                label = str(
                    entry.get("label")
                    or category.partition(":")[2]
                    or entry.get("name")
                    or category
                )
            result.append({"category": category, "label": label})
        return result

    def validate_top_k(self, ids: Sequence[str], k: int) -> tuple[str, ...]:
        """校验内部类别标识序列，并保留候选的原始排序。"""
        if k < 1 or k > len(self._entries):
            raise ValueError("top_k must be between 1 and registry size")
        if not isinstance(ids, (list, tuple)) or len(ids) != k:
            raise ValueError(f"top_k result must contain exactly {k} IDs")
        if any(not isinstance(item, str) or item not in self._entries for item in ids):
            raise ValueError("top_k result contains an unknown category ID")
        if len(set(ids)) != len(ids):
            raise ValueError("top_k result contains duplicate category IDs")
        return tuple(ids)

    def details(self, ids: Sequence[str]) -> list[dict[str, str]]:
        """根据类别标识读取路径与描述，并拒绝重复或未知类别。"""
        if not isinstance(ids, (list, tuple)) or not ids or len(set(ids)) != len(ids):
            raise ValueError("candidate IDs must be a nonempty distinct list")
        labels = {entry["category"]: entry["label"] for entry in self.labels()}
        result: list[dict[str, str]] = []
        for category in ids:
            if category not in self._entries:
                raise ValueError(f"unknown category ID: {category}")
            entry = self._entries[category]
            result.append(
                {
                    "category": category,
                    "label": labels[category],
                    "description": str(
                        entry.get("description") or entry.get("definition") or ""
                    ),
                }
            )
        return result

    def frozen_entry(self, category: str) -> dict[str, Any]:
        """返回选中类别的完整标准条目，供后续核对类别和等级。"""
        if category not in self._entries:
            raise ValueError(f"unknown category ID: {category}")
        return {"category": category, **self._entries[category]}
