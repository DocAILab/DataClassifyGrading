"""提供各阶段的 Python 调用入口，保留各阶段目录中带空格的英文名称。"""

from importlib import import_module

from log.run_log import ignore_event


def run_stage1(context, *, planner=None, config=None, report=ignore_event):
    """为当前字段执行元数据获取，并把实时进度发送给调用方提供的日志函数。"""
    stage = import_module(".Metadata Acquisition.main", __name__)
    return stage.run_stage1(context, planner=planner, config=config, report=report)


def run_stage2(context, *, planner=None, config=None, report=ignore_event):
    """为同一字段执行语义解释，并将每个已执行步骤写入共享状态。"""
    stage = import_module(".Semantic Interpretation.main", __name__)
    return stage.run_stage2(context, planner=planner, config=config, report=report)


def run_stage3(context, *, planner=None, config=None, report=ignore_event):
    """依据已取得的证据检索并对齐标准。"""
    stage = import_module(".Standard Alignment.main", __name__)
    return stage.run_stage3(context, planner=planner, config=config, report=report)


def run_stage4(context, *, planner=None, config=None, report=ignore_event):
    """根据标准候选与字段证据完成分类分级。"""
    stage = import_module(".Evidence Reasoning.main", __name__)
    return stage.run_stage4(context, planner=planner, config=config, report=report)
