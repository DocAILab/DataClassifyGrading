"""只读取 SFT_data/clean 的 Planner 正例。索引仅用于审计，监督答案由程序及结束标记组成。"""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path


@dataclass
class Example:
    """保留无填充的整条序列和答案开始位置，避免把长提示复制到标签中。"""

    sample_id: str
    stage: str
    tokens: list[int]
    start: int

    @property
    def target_size(self):
        """包括末尾 EOS 的监督长度。"""
        return len(self.tokens) - self.start


def digest(obj):
    """沿用采样器的规范 JSON 摘要，不需要安装推理框架或加载模型凭据。"""
    text = json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return sha256(text.encode("utf8")).hexdigest()


def validate(row, meta):
    """验证一行的角色、索引、目标程序及其工具序列，拒绝混入 Skill 执行或评审。"""
    if set(row) != {"id", "messages", "completion"}:
        raise ValueError("训练行只能包含 id、messages 和 completion")
    messages, answer = row["messages"], row["completion"]
    if [m["role"] for m in messages] != ["system", "user"] or any(
        set(m) != {"role", "content"} for m in messages
    ):
        raise ValueError("只接受原始单轮 system 和 user 消息")
    if (
        row["id"] != meta["id"]
        or row["id"] != digest([messages, answer])
        or meta["prompt_sha256"] != digest(messages)
    ):
        raise ValueError("消息摘要或索引不一致")
    payload = json.loads(messages[1]["content"])
    program = json.loads(answer)
    if set(program) != {"program"} or not isinstance(program["program"], list):
        raise ValueError("completion 必须只包含 program 数组")
    steps = program["program"]
    if not payload["min_skills"] <= len(steps) <= payload["max_skills"]:
        raise ValueError("计划长度不合法")
    tools = {s["name"] for s in payload["skill_library"]}
    if any(
        set(step) != {"tool", "arguments"}
        or step["tool"] not in tools
        or not isinstance(step["arguments"], dict)
        for step in steps
    ):
        raise ValueError("计划中存在非法工具或参数")
    if meta["stage"] != payload["stage"] or meta["tools"] != [s["tool"] for s in steps]:
        raise ValueError("计划阶段或工具顺序与清洗索引不一致")


def read_clean(root):
    """精确定位清洗版文件并核对完整性，不扫描上级目录，不读取被隔离的数据。"""
    clean = Path(root) / "clean"
    summary = json.loads((clean / "summary.json").read_text(encoding="utf-8-sig"))
    path = clean / "planner.jsonl"
    sha = sha256(path.read_bytes()).hexdigest()
    if sha != summary["training_sha256"]:
        raise ValueError(f"清洗版本校验失败 {path}")
    rows = []
    ids = set()
    prompts = set()
    sources = set()
    with (
        path.open(encoding="utf-8-sig") as f,
        (clean / "index.jsonl").open(encoding="utf-8-sig") as index,
    ):
        for line, (raw, raw_meta) in enumerate(zip(f, index, strict=True), 1):
            try:
                row, meta = json.loads(raw), json.loads(raw_meta)
                validate(row, meta)
                if row["id"] in ids or meta["prompt_sha256"] in prompts:
                    raise ValueError("样本 ID 或提示重复")
                ids.add(row["id"])
                prompts.add(meta["prompt_sha256"])
                sources.add(meta["source_id"])
                rows.append((row, meta["stage"]))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"第 {line} 行训练数据异常，{exc}") from exc
    expected = {stage: stat["clean"] for stage, stat in summary["stages"].items()}
    if (
        not rows
        or len(rows) != summary["kept"]
        or len(sources) != summary["fields"]
        or Counter(s for _, s in rows) != expected
    ):
        raise ValueError("训练行数、字段覆盖或阶段分布与清洗报告不一致")
    return rows, {
        "sha256": sha,
        "samples": len(rows),
        "fields": len(sources),
        "stages": expected,
    }


def encode(row, stage, tokenizer, limit):
    """应用非思考模式模板，逐条验证前缀和目标的分词边界。超长直接拒绝，不丢弃记录。"""
    if not tokenizer.eos_token:
        raise ValueError("分词器需要 EOS")
    prefix = tokenizer.apply_chat_template(
        row["messages"],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    answer = row["completion"] + tokenizer.eos_token
    before, full = tokenizer(
        [prefix, prefix + answer],
        add_special_tokens=False,
        truncation=False,
        return_attention_mask=False,
    )["input_ids"]
    start = len(before)
    if not start or full[:start] != before or full[-1] != tokenizer.eos_token_id:
        raise ValueError(f"{row['id']} 提示分词边界或 EOS 不一致")
    restored = tokenizer.decode(
        full[start:], skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    if restored != answer or len(full) <= start + 1:
        raise ValueError(f"{row['id']} 无法精确还原监督答案")
    if len(full) > limit:
        raise ValueError(
            f"{row['id']} 共 {len(full)} tokens，超过 max_length={limit}。请提高上限，未做截断。"
        )
    return Example(row["id"], stage, full, start)


def prepare(root, tokenizer, limit):
    """遍历每一条真实样本。输出长度统计和分词摘要，以便复现实验和校验续训。"""
    rows, report = read_clean(root)
    examples = []
    checksum = sha256()
    for row, stage in rows:
        item = encode(row, stage, tokenizer, limit)
        examples.append(item)
        checksum.update(
            bytes.fromhex(digest([item.sample_id, item.tokens, item.start]))
        )
    lengths = sorted(len(x.tokens) for x in examples)
    report.update(
        token_sha256=checksum.hexdigest(),
        max_tokens=lengths[-1],
        min_tokens=lengths[0],
        p95_tokens=lengths[math.ceil(len(lengths) * 0.95) - 1],
        tokens=sum(lengths),
        supervised_tokens=sum(x.target_size for x in examples),
        truncated=0,
        stage_max_tokens={
            s: max(len(x.tokens) for x in examples if x.stage == s)
            for s in report["stages"]
        },
    )
    return examples, report
