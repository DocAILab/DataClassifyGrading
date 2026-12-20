"""维护单个字段跨阶段共享的推理状态，包括初始化、快照读取和观测的原子提交。"""

from collections.abc import Mapping
from copy import deepcopy
from threading import RLock

from src.skill_runtime.core import SkillExecutionError
from src.skill_runtime.metadata import REQUESTABLE_FIELDS
from src.skill_runtime.model import validate_evidence

from .evidence import acquired_raw, assemble_pool_evidence, available_contracts
from .metadata import publish_metadata


# 这些索引、账本和派生视图由状态管理器更新；Skill 提交的是产生它们的业务数据。
_MANAGED_KEYS = frozenset(
    {
        "_metadata_record_id",
        "_provenance",
        "availability_ledger",
        "current_metadata",
        "available_metadata",
        "missing_metadata_type",
        "missing_metadata_types",
        "available_evidence",
        "all_available_evidence",
    }
)


def _refresh_views(record, state, contracts, requestable_fields):
    """从已取得的属性重建公开视图，同时保留后续阶段产生的语义查询。"""
    provenance = state["_provenance"]
    raw = acquired_raw(record, state, contracts)
    state["current_metadata"] = raw
    state["available_metadata"] = {"domain": record.domain, **raw}
    # missing 指尚未取得；一次批量返回没有某属性，不代表已查明该属性在源中不存在。
    missing = [key for key in requestable_fields if key not in raw]
    state["missing_metadata_types"] = missing
    if missing:
        state["missing_metadata_type"] = missing[0]
    else:
        state.pop("missing_metadata_type", None)
        provenance.pop("missing_metadata_type", None)
    evidence = assemble_pool_evidence(record, state, contracts)
    for key in ("available_evidence", "all_available_evidence"):
        state[key] = evidence
        provenance[key] = "validated-evidence-bundle"
    if (
        "semantic_query" not in state
        or provenance.get("semantic_query") == "metadata-stage-evidence"
    ):
        state["semantic_query"] = evidence
        provenance["semantic_query"] = "metadata-stage-evidence"


def _initial_values(record, initial, contracts, requestable_fields) -> dict:
    """复制同一记录的已有状态，空状态只以公开字段名和领域初始化。"""
    state = deepcopy(dict(initial))
    identity = state.get("available_metadata", {})
    if (
        state.get("_metadata_record_id", record.source_id) != record.source_id
        or identity.get("domain", record.domain) != record.domain
        or identity.get("field_name", record.field_name) != record.field_name
    ):
        raise SkillExecutionError("metadata state belongs to another source record")
    state["_metadata_record_id"] = record.source_id
    state.setdefault("_provenance", {})
    state.setdefault(
        "availability_ledger",
        [
            {
                "scope": "record",
                "target": record.field_name,
                "type": "field_name",
                "status": "obtained",
                "skill": "initial-input",
                "source": "public-input",
                "value": record.field_name,
            }
        ],
    )
    _refresh_views(record, state, contracts, requestable_fields)
    return state


class InferenceState(Mapping):
    """同一字段的所有阶段共享这个对象；读取返回副本，写入以一次完整 Skill 观测为单位。"""

    def __init__(
        self,
        record,
        initial=None,
        *,
        contracts=None,
        requestable_fields=REQUESTABLE_FIELDS,
    ):
        """根据公开输入建立初始视图，也可从已有的同字段状态恢复。"""
        if isinstance(initial, InferenceState):
            initial.require_record(record)
            with initial._lock:
                contracts = {**initial._contracts, **(contracts or {})}
                initial = initial.snapshot()
        self._record = record
        self._lock = RLock()
        self._contracts = dict(contracts or {})
        values = _initial_values(
            record, initial or {}, self._contracts, requestable_fields
        )
        # 旧调用者可传入自行维护的字典；保留这一引用使其手动写入仍对后续 Skill 可见。
        self._legacy_dict = initial if isinstance(initial, dict) else None
        self._publish(values)

    def require_record(self, record):
        """核对状态的领域、字段名和源记录标识，避免在不同字段之间串用证据。"""
        if self._record != record:
            raise SkillExecutionError(
                "inference state belongs to another source record"
            )

    def __getitem__(self, key):
        """读取一项状态；调用者可以修改返回的嵌套值而不会改变已提交的数据。"""
        with self._lock:
            return deepcopy(self._values[key])

    def __iter__(self):
        """按读取时的顺序遍历状态键，后续提交不会改变本次迭代。"""
        with self._lock:
            return iter(tuple(self._values))

    def __len__(self):
        """给出当前已经发布的状态项数。"""
        with self._lock:
            return len(self._values)

    def __contains__(self, key):
        """检查状态键是否已经发布，无需复制其内容。"""
        with self._lock:
            return key in self._values

    def snapshot(self):
        """取得可独立保存或传给调用者的完整状态快照。"""
        with self._lock:
            return deepcopy(self._values)

    def acquired_raw(self, contracts=None):
        """在同一份已提交状态上读取已实际取得且有来源的原始属性。"""
        with self._lock:
            sources = {**self._contracts, **(contracts or {})}
            return deepcopy(acquired_raw(self._record, self._values, sources))

    def assemble_evidence(self, contracts=None, *, categories=None):
        """按指定生产阶段汇集公开证据，保留随状态保存的外部包契约。"""
        with self._lock:
            sources = {**self._contracts, **(contracts or {})}
            return deepcopy(
                assemble_pool_evidence(
                    self._record, self._values, sources, categories=categories
                )
            )

    def _publish(self, values):
        """发布已经完全校验的草稿，同时兼容外部持有的旧字典。"""
        if self._legacy_dict is None:
            self._values = values
        else:
            self._legacy_dict.clear()
            self._legacy_dict.update(values)
            self._values = self._legacy_dict

    def commit_observation(self, context, observation, inputs, *, contract=None):
        """按声明校验并发布本步输出、来源和证据视图，计算途中抛出异常会保留原状态。"""
        self.require_record(context.record)
        if context.state is not self:
            raise SkillExecutionError("observation belongs to another inference state")
        name = observation.skill
        with self._lock:
            contracts = {**self._contracts, **context.skill_contracts}
            if contract is None:
                contract = available_contracts(contracts, sources=[name]).get(name)
            if (
                contract is None
                or contract.name != name
                or observation.status not in ("success", "unavailable", "error")
            ):
                raise SkillExecutionError("invalid Skill observation")
            if contract.dsl not in {
                "metadata_acquisition",
                "semantic_interpretation",
                "standard_alignment",
                "evidence_reasoning",
            }:
                raise SkillExecutionError(f"unknown Skill category: {contract.dsl}")
            # 事务中的可变对象只属于本步；观测、来源和派生视图准备好后一次写回。
            draft = deepcopy(self._values)
            if observation.status == "success":
                if not isinstance(observation.data, Mapping) or set(
                    observation.data
                ) != set(contract.produces):
                    raise SkillExecutionError(
                        f"{name}: outputs differ from declared result"
                    )
                if _MANAGED_KEYS.intersection(observation.data):
                    raise SkillExecutionError(
                        f"{name}: outputs overwrite managed state keys"
                    )
                # 包可以直接返回观测；即便未经过模型响应解析，也要整组核验再写入。
                if contract.dsl == "semantic_interpretation":
                    validate_evidence(observation, contract)
                elif contract.dsl == "standard_alignment":
                    from .alignment import validate_observation

                    validate_observation(context, observation, contract)
                draft.update(deepcopy(dict(observation.data)))
                draft["_provenance"].update(dict.fromkeys(observation.data, name))
                # 分类、等级与最终结果必须在同一份草稿中通过目录核验后再发布。
                if contract.dsl == "evidence_reasoning":
                    from .reasoning import publish_reasoning

                    publish_reasoning(context, draft, observation, contract)
            reports_missing = (
                contract.dsl == "metadata_acquisition"
                and publish_metadata(self._record, draft, observation, inputs, contract)
            )
            # 即使是调用者直接传入的外部 Skill，本次输出也使用它自己的契约生成证据。
            contracts[name] = contract
            _refresh_views(
                self._record,
                draft,
                contracts,
                context.metadata_lookup.requestable_fields,
            )
            if reports_missing and draft["missing_metadata_types"]:
                draft["_provenance"]["missing_metadata_type"] = name
            context.skill_contracts[name] = contract
            self._contracts = contracts
            self._publish(draft)
