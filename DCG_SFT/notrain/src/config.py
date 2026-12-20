"""读取框架根目录的 config.yaml，为数据集、模型服务和各阶段提供同一份设置。"""

from dataclasses import dataclass
from pathlib import Path

import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


@dataclass(frozen=True)
class StageLimits:
    """记录一个阶段内允许模型规划的最少和最多 Skill 数。"""

    min_skills: int
    max_skills: int

    def __post_init__(self):
        """检查步数类型、顺序和全局上限，具体阶段的限制由 FrameworkConfig 校验。"""
        if not (
            type(self.min_skills) is int
            and type(self.max_skills) is int
            and 1 <= self.min_skills <= self.max_skills <= 5
        ):
            raise ValueError("阶段预算须满足 1 <= min_skills <= max_skills <= 5")


@dataclass(frozen=True)
class ModelConfig:
    """保存模型连接与生成参数，api_key_env 指定环境变量名和本机凭据的标识。"""

    base_url: str | None
    name: str | None
    api_key_env: str
    temperature: float
    max_tokens: int
    timeout_seconds: float
    enable_thinking: bool | None = None
    request_retries: int = 0
    plan_retries: int = 0

    def __post_init__(self):
        """确保错误重试预算和模型开关可用于发送请求。"""
        if type(self.request_retries) is not int or self.request_retries < 0:
            raise ValueError("request_retries 须为非负整数")
        if type(self.plan_retries) is not int or self.plan_retries < 0:
            raise ValueError("plan_retries 须为非负整数")
        if self.enable_thinking is not None and type(self.enable_thinking) is not bool:
            raise ValueError("enable_thinking 须为布尔值")


@dataclass(frozen=True)
class FrameworkConfig:
    """保存一次推理使用的数据目录、模型设置和按顺序声明的阶段预算。"""

    data_dir: Path
    model: ModelConfig
    stages: dict[str, StageLimits]

    def __post_init__(self):
        """只有语义解释阶段可超过三步，读取 YAML 和直接替换配置时都检查阶段预算。"""
        for name, limits in self.stages.items():
            if name != "semantic_interpretation" and limits.max_skills > 3:
                raise ValueError(f"{name} 须满足 1 <= min_skills <= max_skills <= 3")


def load_config(path: Path | str = DEFAULT_CONFIG) -> FrameworkConfig:
    """读取指定 YAML，依据配置文件的位置解析数据路径并验证每个阶段的预算。"""
    path = Path(path).resolve()
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    stages = {name: StageLimits(**limits) for name, limits in values["stages"].items()}
    return FrameworkConfig(
        (path.parent / values["data_dir"]).resolve(),
        ModelConfig(**values["model"]),
        stages,
    )
