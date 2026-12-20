"""并发运行金融验证集的四阶段推理，逐条保存分类分级结果并支持断点续跑。"""

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

# 直接运行 src/batch.py 时，与单条推理入口使用相同的包路径。
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.chat import chat_generator
from src.config import DEFAULT_CONFIG, load_config
from src.data.finance import LEVEL_CODES, load_finance_val
from src.main import run_inference
from src.skill_runtime.metadata import FIELDS


DEFAULT_OUTPUT = DEFAULT_CONFIG.parent / "results" / "finance_val422_final.json"
_LEVEL_NAMES = {code: label for label, code in LEVEL_CODES.items()}
# 认证或额度错误会影响整批字段；保留已发出的并发任务，停止发起新任务。
_ACCOUNT_ERROR = re.compile(
    r"\b(?:401|402|403)\b|insufficient[_ ]quota|insufficient (?:balance|credit)"
    r"|invalid[_ ]api[_ ]key|unauthorized|payment required|余额不足|额度不足|无可用额度",
    re.IGNORECASE,
)


def _default_output(dataset):
    """为去掉描述列的实验使用独立断点，避免相同 UUID 命中全字段结果。"""
    columns = dataset.metadata_lookup.source_fields
    if not any(key.endswith("_description") for key in columns):
        return DEFAULT_OUTPUT.with_name("finance_val422_no_description.json")
    return DEFAULT_OUTPUT


def _validate_prediction(dataset, category, level):
    """只对照独立行业标准目录核验预测组合，返回选中类别的完整路径。"""
    entry = dataset.category_catalog.frozen_entry(category)
    if level != entry["grading_level"]:
        raise ValueError(f"预测等级 {level!r} 与类别 {category} 的标准等级不符")
    return entry["path"]


def _load_checkpoint(path, dataset, model):
    """按下标和 UUID 确认断点属于当前样本，避免误用其他批次的预测。"""
    if not path.exists():
        return {}
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{path} 必须是结果数组")
    saved = {}
    for row in rows:
        index = row["index"]
        if type(index) is not int or not 0 <= index < len(dataset.records):
            raise ValueError(f"断点中的样本下标无效：{index!r}")
        record = dataset.records[index]
        # 早期全字段实验没有记录输入列，按当时完整的元数据结构读取。
        if (
            tuple(row.get("source_fields", FIELDS))
            != dataset.metadata_lookup.source_fields
        ):
            raise ValueError(
                f"断点中的元数据列与当前数据集不符，请另选输出文件：{path}"
            )
        if (
            index in saved
            or row["source_id"] != record.source_id
            or row["field_name"] != record.field_name
            or row["model"] != model
        ):
            raise ValueError(f"断点中下标 {index} 重复或与当前样本、模型不匹配")
        if row["status"] == "completed":
            _validate_prediction(dataset, row["category"], row["grading_level"])
        saved[index] = row
    return saved


def _save_checkpoint(path, saved):
    """由主线程按源文件顺序写入同目录临时文件，再原子替换已有断点。"""
    rows = [saved[index] for index in sorted(saved)]
    stream = NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    )
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(rows, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _predict(dataset, index, settings, model):
    """为一次尝试创建独立模型回调和推理状态，汇总计划、结果与错误。"""
    record = dataset.records[index]
    started = perf_counter()
    row = {
        "index": index,
        "source_id": record.source_id,
        "field_name": record.field_name,
        "model": model,
        "source_fields": list(dataset.metadata_lookup.source_fields),
        "status": "failed",
        "category": None,
        "grading_level": None,
        "stages": {},
        "error": None,
    }
    try:
        context, result = run_inference(
            dataset,
            index,
            config=settings,
            generate=chat_generator(settings.model),
            terminal=False,
        )
        row["stages"] = {
            name: {"status": stage.status, "plan": list(stage.plan)}
            for name, stage in result.stages.items()
        }
        # 与单条入口共用语义证据视图，保留每个译名及其解释，便于逐条复核。
        row["semantics"] = context.state["available_evidence"]["semantics"]
        # 部分完成的阶段保留轨迹，只有完整推理才记录正式预测。
        if result.status == "completed":
            category = context.state["category"]
            level = context.state["grading_level"]
            path = _validate_prediction(dataset, category, level)
            row.update(
                category=category,
                category_path=path,
                grading_level=level,
                sensitivity_level=_LEVEL_NAMES[level],
            )
        row.update(status=result.status, error=result.error)
        if result.status == "unavailable" and result.steps:
            row["error"] = result.steps[-1].observation.summary
    except Exception as exc:
        row["error"] = str(exc) or type(exc).__name__
    row["duration_ms"] = round((perf_counter() - started) * 1000)
    return row


def run_batch(dataset, settings, output=None, *, workers=8, retries=1, limit=None):
    """每条最多额外重试 retries 次，续跑时跳过已有成功记录，返回目标范围的结果。"""
    total = len(dataset.records) if limit is None else limit
    if workers < 1 or retries < 0 or not 1 <= total <= len(dataset.records):
        raise ValueError("并发数须为正，重试数须非负，处理条数须在数据集范围内")
    output = _default_output(dataset) if output is None else Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model = os.environ.get("DCG_MODEL") or settings.model.name
    saved = _load_checkpoint(output, dataset, model)
    queue = deque(
        (index, 0)
        for index in range(total)
        if saved.get(index, {}).get("status") != "completed"
    )
    completed = total - len(queue)
    print(f"已完成 {completed}/{total}，并发 {workers}，结果文件 {output}", flush=True)

    # 同时只提交 workers 个任务，出现全局认证问题后无需清理数百个待运行请求。
    stopped = False
    pending = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while pending or (queue and not stopped):
            while queue and not stopped and len(pending) < workers:
                index, retry = queue.popleft()
                task = pool.submit(_predict, dataset, index, settings, model)
                pending[task] = retry
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for task in done:
                retry = pending.pop(task)
                row = task.result()
                index = row["index"]
                previous = saved.get(index, {})
                row["attempts"] = previous.get("attempts", 0) + 1
                row["duration_ms"] += previous.get("duration_ms", 0)
                saved[index] = row
                _save_checkpoint(output, saved)
                if row["status"] == "completed":
                    completed += 1
                elif _ACCOUNT_ERROR.search(row["error"] or ""):
                    stopped = True
                elif retry < retries:
                    queue.append((index, retry + 1))
                detail = row["error"] or row["grading_level"] or row["status"]
                print(
                    f"[{completed}/{total}] index={index} {row['status']} · {detail}",
                    flush=True,
                )
    if stopped:
        print("模型服务返回认证或额度错误，已停止提交新任务。", file=sys.stderr)
    return [saved[index] for index in range(total) if index in saved]


def main(argv=None):
    """从配置加载一次数据集；目标范围有任何缺失或失败记录时返回非零退出码。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="框架配置")
    parser.add_argument(
        "--output", type=Path, help="结果兼断点文件，默认按数据版本区分"
    )
    parser.add_argument("--workers", type=int, default=8, help="并发推理字段数")
    parser.add_argument("--retries", type=int, default=1, help="每条失败后额外重试次数")
    parser.add_argument("--limit", type=int, help="仅处理前 N 条，默认处理全部字段")
    args = parser.parse_args(argv)
    settings = load_config(args.config)
    dataset = load_finance_val(settings.data_dir)
    output = args.output or _default_output(dataset)
    rows = run_batch(
        dataset,
        settings,
        output,
        workers=args.workers,
        retries=args.retries,
        limit=args.limit,
    )
    total = args.limit or len(dataset.records)
    completed = sum(row["status"] == "completed" for row in rows)
    print(f"本批完成 {completed}/{total}，结果已保存到 {output}", flush=True)
    return 0 if completed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
