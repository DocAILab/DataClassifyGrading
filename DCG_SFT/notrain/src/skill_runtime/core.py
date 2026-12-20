"""加载 Skill 定义，为每个执行入口统一校验调用参数和返回结构。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.util import spec_from_file_location
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

import yaml


class SkillExecutionError(ValueError):
    """携带执行失败原因和可供回放的附加信息。"""

    def __init__(self, message: str, *, metadata: Mapping | None = None):
        """保存异常文本，并复制这次失败的元数据。"""
        super().__init__(message)
        self.metadata = dict(metadata or {})


@dataclass(frozen=True)
class Observation:
    """记录一次调用的技能名称、状态、摘要、输出数据和执行信息。"""

    skill: str
    status: str
    summary: str
    data: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SkillContract:
    """描述已加载的 Skill，包括输入、输出、终止标志和提示正文。"""

    name: str
    dsl: str
    purpose: str
    required_inputs: tuple[str, ...]
    optional_inputs: tuple[str, ...]
    produces: tuple[str, ...]
    terminal: bool
    body: str
    folder: Path
    entrypoint: Path
    callable_name: str
    settings: Mapping[str, Any] = field(default_factory=dict)


def _local_file(folder: Path, relative: str) -> Path:
    """解析清单中的相对路径；定义、额外提示和入口脚本都应随本包一起迁移。"""
    path = (folder / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(folder):
        raise ValueError(f"Skill 资源超出包目录：{relative}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


@lru_cache(maxsize=1024)
def _parse_yaml(text: str):
    """复用相同文本的 YAML 解析结果，清单或定义修改后会按新文本重新解析。"""
    return yaml.safe_load(text)


def read_contract(folder: Path) -> SkillContract:
    """按包内清单读取定义、模型提示、入口和专属设置，Skill 的标识取自清单。"""
    folder = Path(folder).resolve()
    manifest = _parse_yaml((folder / "skill.yaml").read_text(encoding="utf-8"))
    definition = _local_file(folder, manifest["definition"]).read_text(encoding="utf-8")
    opening, header, body = definition.split("---", 2)
    spec = _parse_yaml(header)
    if opening.strip() or spec["name"] != manifest["name"] or not spec["dsl"]:
        raise ValueError(f"Skill 定义与清单不一致：{folder}")
    # 默认直接使用定义正文；希望单独编辑执行提示的包可在清单中声明 prompt。
    if "prompt" in manifest:
        body = _local_file(folder, manifest["prompt"]).read_text(encoding="utf-8")
    entrypoint = _local_file(folder, manifest["entrypoint"])
    settings = manifest.get("settings", {})
    if not body.strip() or not isinstance(settings, dict) or entrypoint.suffix != ".py":
        raise ValueError(f"Skill 的正文、settings 或 Python 入口无效：{folder}")
    return SkillContract(
        spec["name"],
        spec["dsl"],
        manifest["purpose"],
        tuple(spec["required_inputs"]),
        tuple(spec["optional_inputs"]),
        tuple(spec["produces"]),
        spec["terminal"],
        body.strip(),
        folder,
        entrypoint,
        manifest["callable"],
        deepcopy(settings),
    )


class _SkillPathFinder:
    """仅翻译 Skill 的私有导入名称，初始化、并发等待及失败重试均由 Python 导入机制负责。"""

    def __init__(self):
        """记录无法直接按 Python 模块名定位的目录或入口文件。"""
        self.paths: dict[str, Path] = {}

    def find_spec(self, fullname, path=None, target=None):
        """普通包执行其初始化脚本，没有初始化脚本的目录作为命名空间包。"""
        location = self.paths.get(fullname)
        if location is None:
            return None
        if location.is_dir():
            init = location / "__init__.py"
            if init.is_file():
                return spec_from_file_location(
                    fullname, init, submodule_search_locations=[str(location)]
                )
            spec = ModuleSpec(fullname, loader=None, is_package=True)
            spec.submodule_search_locations = [str(location)]
            return spec
        return spec_from_file_location(fullname, location)


_skill_paths = _SkillPathFinder()
sys.meta_path.insert(0, _skill_paths)


def entry_module(contract: SkillContract) -> ModuleType:
    """将包根与带点的文件名映射为独立模块名，再以标准方式导入及解析相对依赖。"""
    parent = contract.folder
    name = "_dcg_skill_" + sha256(str(parent).encode()).hexdigest()
    _skill_paths.paths[name] = parent
    for part in contract.entrypoint.parent.relative_to(parent).parts:
        parent = parent / part
        if "." in part:
            name += "._dir_" + sha256(part.encode()).hexdigest()
            _skill_paths.paths[name] = parent
        else:
            name += "." + part
    stem = contract.entrypoint.stem
    if "." in stem:
        name += "._entry_" + sha256(contract.entrypoint.name.encode()).hexdigest()
        _skill_paths.paths[name] = contract.entrypoint
    elif stem != "__init__":
        name += "." + stem
    return import_module(name)


def discover_skills(category_dir: Path) -> dict[str, Callable]:
    """发现目录下的 Skill，按各自清单加载入口，返回以声明名称索引的可调用对象。"""
    contracts = {}
    for manifest in sorted(Path(category_dir).glob("*/skill.yaml")):
        contract = read_contract(manifest.parent)
        if contract.name in contracts:
            raise ValueError(f"重复的 Skill 名称：{contract.name}")
        contracts[contract.name] = contract
    entries = {}
    for name, contract in contracts.items():
        function = getattr(entry_module(contract), contract.callable_name)
        handler = getattr(function, "_skill_handler", None)
        if not callable(function):
            raise ValueError(
                f"Skill 入口不可调用：{contract.entrypoint}:{contract.callable_name}"
            )
        entries[name] = _bind_contract(
            contract, handler or function, pass_contract=handler is not None
        )
    return entries


def generation_metadata(generate: Callable) -> dict:
    """获取模型后端记录的最近一次生成信息。"""
    metadata = getattr(generate, "last_generation_metadata", None)
    return dict(metadata) if isinstance(metadata, Mapping) else {}


def decode_observation_object(text: str) -> Mapping:
    """从回复解析一个 JSON 对象，可接受 Markdown 代码围栏，并检查尾部内容。"""
    if not isinstance(text, str) or not text.strip():
        raise SkillExecutionError("Skill response must be non-empty JSON")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines.pop()
        cleaned = "\n".join(lines).strip()
    if not cleaned.startswith("{"):
        raise SkillExecutionError("Skill response must be one JSON object")
    try:
        value, end = json.JSONDecoder().raw_decode(cleaned)
    except json.JSONDecodeError as exc:
        raise SkillExecutionError(f"Skill response is invalid JSON: {exc.msg}") from exc
    if cleaned[end:].strip():
        raise SkillExecutionError("Skill response contains trailing content")
    return value


def _bind_contract(contract, handler, *, pass_contract):
    """为装饰器处理函数或普通两参数入口统一校验输入输出，无须按 Skill 名称分支。"""
    required = set(contract.required_inputs)
    allowed = required.union(contract.optional_inputs)

    def run(context, inputs) -> Observation:
        """验证实际输入的来源和成功观测的输出，返回 Skill 自身的处理结果。"""
        from src.state.evidence import validate_consumed_inputs
        from .metadata import present

        if not isinstance(inputs, Mapping) or not required <= inputs.keys() <= allowed:
            raise SkillExecutionError(
                f"{contract.name}: arguments do not match declared inputs"
            )
        if any(not present(inputs[key]) for key in required):
            raise SkillExecutionError(
                f"{contract.name}: required inputs must be nonempty"
            )
        if hasattr(context, "skill_contracts"):
            context.skill_contracts[contract.name] = contract
        validate_consumed_inputs(context, inputs)
        observation = (
            handler(context, dict(inputs), contract)
            if pass_contract
            else handler(context, dict(inputs))
        )
        if observation.skill != contract.name:
            raise SkillExecutionError(
                f"{contract.name}: returned another Skill's observation"
            )
        if observation.status == "success" and set(observation.data) != set(
            contract.produces
        ):
            raise SkillExecutionError(
                f"{contract.name}: output keys differ from its definition"
            )
        return observation

    run.__module__ = handler.__module__
    run.__qualname__ = handler.__qualname__
    run.__doc__ = handler.__doc__ or contract.purpose
    run.contract = contract
    return run


def skill(entrypoint: str):
    """从入口的上级目录找到所属 Skill 清单，为直接导入与框架发现提供相同的执行接口。"""
    folder = next(
        (p for p in Path(entrypoint).resolve().parents if (p / "skill.yaml").is_file()),
        None,
    )
    if folder is None:
        raise ValueError(f"入口缺少所属 Skill 包的清单：{entrypoint}")
    contract = read_contract(folder)

    def decorate(handler):
        """保留原处理函数，目录发现时可用该包最新的本地配置进行绑定。"""
        run = _bind_contract(contract, handler, pass_contract=True)
        run._skill_handler = handler
        return run

    return decorate
