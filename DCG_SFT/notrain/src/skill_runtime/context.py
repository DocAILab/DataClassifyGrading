"""定义一次字段推理的初始输入，以及各 Skill 可访问的状态与外部资源。"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from src.state import InferenceState

from .category_catalog import CategoryCatalog
from .metadata import PoolMetadata
from .core import SkillContract


@dataclass(frozen=True)
class MetadataRecord:
    """保存领域、字段名和定位源记录所用的标识。"""

    domain: str
    field_name: str
    source_id: str

    @property
    def metadata(self):
        """构造初始可见元数据，其中仅包含字段名。"""
        return {"field_name": self.field_name}


@dataclass
class SkillContext:
    """将当前字段、取证状态、元数据查询、标准目录与模型调用绑定到同一次推理。"""

    # 源记录与私有查询对象分别保存，提示构造器按需取得可见字段。
    record: MetadataRecord
    metadata_lookup: PoolMetadata
    state: InferenceState | Mapping[str, Any] | None = None
    category_catalog: CategoryCatalog | None = None
    generate: Callable | None = None
    correction_context: Mapping | None = None
    include_comparison_explanation: bool = True
    # 当前推理实际装载的包可提供自己的输出校验和发布规则，也可位于外部目录。
    skill_contracts: dict[str, SkillContract] = field(default_factory=dict)

    def __post_init__(self):
        """接入本次推理的共享状态，直接构造上下文时也会在任何阶段执行前初始化。"""
        if isinstance(self.state, InferenceState):
            self.state.require_record(self.record)
        else:
            self.state = InferenceState(
                self.record,
                self.state,
                contracts=self.skill_contracts,
                requestable_fields=self.metadata_lookup.requestable_fields,
            )

    def acquired_raw(self):
        """获取初始字段名及已经由元数据 Skill 取得的原始属性。"""
        return self.state.acquired_raw(self.skill_contracts)

    def assemble_evidence(self):
        """生成当前步骤可消费的证据视图，保留证据类型与来源。"""
        return self.state.assemble_evidence(self.skill_contracts)
