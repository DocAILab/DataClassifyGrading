"""将一次推理的进度实时显示在终端，并将同一组事件逐行保存为 UTF-8 JSON。"""

from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
_COLORS = {"info": "36", "success": "32", "warning": "33", "error": "31"}
_OUTCOMES = {
    "completed": ("完成", "success"),
    "success": ("完成", "success"),
    "unavailable": ("数据不可用", "warning"),
    "interrupted": ("中断", "warning"),
    "failed": ("失败", "error"),
}


def ignore_event(event, message, *, level="info", **details):
    """单独调用阶段时可使用此回调，沿用相同的事件接口。"""


def elapsed_ms(started):
    """用单调时钟计算从 started 到当前的毫秒数。"""
    return round((perf_counter() - started) * 1000)


def report_outcome(report, event, title, started, status, detail, **fields):
    """让运行、规划和步骤的结果使用同一套中文状态、颜色和耗时格式。"""
    label, level = _OUTCOMES[status]
    duration = elapsed_ms(started)
    message = f"{title} {label}（{duration} ms）"
    if detail:
        message += f" · {detail}"
    report(event, message, level=level, status=status, duration_ms=duration, **fields)


class RunLog:
    """为本次推理的独立文件和终端写入带时间的进度事件。"""

    def __init__(self, path, stream, *, terminal=True):
        """绑定本次文件，记录起始时刻并检查终端是否适合显示颜色。"""
        self.path = path
        self._stream = stream
        self._start = perf_counter()
        self._terminal = sys.stderr if terminal else None
        self._color = (
            self._terminal is not None
            and self._terminal.isatty()
            and "NO_COLOR" not in os.environ
            and os.environ.get("TERM") != "dumb"
        )

    def emit(self, event, message, *, level="info", **details):
        """先写入并刷新结构化日志，再将同一事件显示为一行实时进度。"""
        now = datetime.now().astimezone()
        elapsed = elapsed_ms(self._start)
        row = {
            "timestamp": now.isoformat(timespec="milliseconds"),
            "elapsed_ms": elapsed,
            "level": level,
            "event": event,
            "message": message,
            **details,
        }
        self._stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._stream.flush()

        if self._terminal is None:
            return
        # 将换行和控制字符约束在本行内，文件保留原文；颜色只来自上方固定色表。
        stage = details.get("stage")
        label = f"{stage} · {event}" if stage else event
        text = f"[{level.upper()}] [{label}] {message}"
        text = "".join(char if char.isprintable() else " " for char in text)
        if self._color and level in _COLORS:
            text = f"\x1b[{_COLORS[level]}m{text}\x1b[0m"
        try:
            print(
                f"{now:%H:%M:%S} +{elapsed / 1000:7.3f}s {text}",
                file=self._terminal,
                flush=True,
            )
        except BrokenPipeError:
            # 管道的读取方已退出，后续事件仍可以写入本次运行文件。
            self._terminal = None

    def finish(self, status, *, attempted_steps=None, error=None):
        """写入本次运行的最终结果，包括已知的步数或启动阶段的错误。"""
        fields = {"error": error}
        detail = error
        if attempted_steps is not None:
            fields["attempted_steps"] = attempted_steps
            detail = f"已尝试 {attempted_steps} 步"
        report_outcome(
            self.emit, "run.end", "推理", self._start, status, detail, **fields
        )


@contextmanager
def open_run_log(index, *, terminal=True):
    """在加载配置前创建日志，退出时记录未处理的异常或用户中断并关闭文件。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    time_tag = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    index_tag = str(index) if isinstance(index, int) else "unknown"
    path = OUTPUT_DIR / f"{time_tag}_index-{index_tag}_{uuid4().hex[:12]}.jsonl"
    # 排他创建，重复或并发运行相同字段时分别保存各自的事件。
    with path.open("x", encoding="utf-8", errors="backslashreplace") as stream:
        log = RunLog(path, stream, terminal=terminal)
        log.emit(
            "run.start",
            f"开始推理，样本下标 {index}，日志文件 {path}",
            index=index,
            log_file=str(path),
        )
        try:
            yield log
        except KeyboardInterrupt:
            log.finish("interrupted", error="用户中断")
            raise
        except Exception as exc:
            log.finish("failed", error=str(exc) or type(exc).__name__)
            raise
