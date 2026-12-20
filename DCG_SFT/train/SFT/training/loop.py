"""Planner 的全量 LoRA 训练循环。逐样本累积梯度、保存断点、验证每轮实际覆盖的样本 ID。"""

from collections import Counter
import json
import math
import random
from time import monotonic

import torch

from .model import loss_for


def write_json(path, data):
    """先写临时文件，防止中途退出留下半份统计。"""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    tmp.replace(path)


def groups(n, seed, epoch, accumulation):
    """每个 epoch 随机无放回地遍历全部行，保留最后不满一个累积批次的样本。"""
    order = list(range(n))
    random.Random(seed + epoch).shuffle(order)
    return [order[i : i + accumulation] for i in range(0, n, accumulation)]


def lr_at(step, total, peak, warmup):
    """学习率先线性预热再余弦衰减，step 从零开始，最后一批仍然执行更新。"""
    warmup = min(warmup, total)
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup))) / 2


def checkpoint(folder, model, optimizer, run_id, step, consumed):
    """仅在完成优化步后保存适配器、优化器和随机状态，避免恢复部分累积梯度。"""
    target = folder / f"checkpoint-{step}"
    temp = folder / f".checkpoint-{step}.pending"
    if target.exists():
        raise FileExistsError(f"已有断点 {target}，请从最新断点继续")
    model.save_pretrained(temp, safe_serialization=True, save_embedding_layers=False)
    state = dict(
        run_id=run_id,
        step=step,
        consumed=consumed,
        optimizer=optimizer.state_dict(),
        cpu_rng=torch.get_rng_state(),
        gpu_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )
    torch.save(state, temp / "training_state.pt")
    temp.rename(target)


def restore(path, model, optimizer, run_id):
    """只恢复同一数据、基座和配置的本地断点，校验实际装载的 LoRA 权重。"""
    from peft import set_peft_model_state_dict, get_peft_model_state_dict
    from safetensors.torch import load_file

    state = torch.load(
        path / "training_state.pt", weights_only=True, map_location="cpu"
    )
    if state["run_id"] != run_id:
        raise ValueError("断点与当前数据、基座、分词或训练参数不匹配")
    weights = load_file(path / "adapter_model.safetensors")
    set_peft_model_state_dict(model, weights)
    active = get_peft_model_state_dict(model, save_embedding_layers=False)
    if active.keys() != weights.keys() or any(
        not torch.equal(v.detach().cpu(), weights[k]) for k, v in active.items()
    ):
        raise ValueError("恢复的适配器权重与原文件不一致")
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    if state["gpu_rng"]:
        torch.cuda.set_rng_state_all(state["gpu_rng"])
    return state["step"], state["consumed"]


def fit(model, trainable, examples, tokenizer, cfg, folder, run_id, resume=None):
    """单进程完成全量训练。批次内按样本平均损失，每条程序都参与一次反向传播。"""
    params = list(trainable.values())
    optimizer = torch.optim.AdamW(
        params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    steps_per_epoch = math.ceil(len(examples) / cfg["gradient_accumulation_steps"])
    total = steps_per_epoch * cfg["epochs"]
    step, seen = (
        (0, []) if resume is None else restore(resume, model, optimizer, run_id)
    )
    if step > total or not 0 <= step:
        raise ValueError("断点超出训练范围")
    wanted = Counter(item.sample_id for item in examples)
    # 恢复时不仅核对步数，还验证已经消费的行顺序。日志按 step 重写，避免断点后的重复记录。
    schedule = [
        batch
        for epoch in range(cfg["epochs"])
        for batch in groups(
            len(examples), cfg["seed"], epoch, cfg["gradient_accumulation_steps"]
        )
    ]
    if seen != [examples[i].sample_id for batch in schedule[:step] for i in batch]:
        raise ValueError("断点中的样本覆盖记录不匹配")
    log_path = folder / "steps.jsonl"
    if resume:
        records = log_path.read_text(encoding="utf8").splitlines()[:step]
        if len(records) != step or any(
            json.loads(r)["step"] != i for i, r in enumerate(records, 1)
        ):
            raise ValueError("断点训练日志与步数不一致")
        log_path.write_text("\n".join(records) + "\n", encoding="utf8")
    print(f"开始训练，样本 {len(examples)}，更新 {step}/{total}", flush=True)
    with log_path.open("a", encoding="utf8") as log:
        for batch in schedule[step:]:
            started = monotonic()
            lr = lr_at(step, total, cfg["learning_rate"], cfg["warmup_steps"])
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for i in batch:
                item = examples[i]
                loss = loss_for(model, item)
                if not torch.isfinite(loss.detach()).item():
                    raise FloatingPointError(f"样本 {item.sample_id} 的损失不是有限数")
                # 尾批按实际样本数归一化，否则最后十条样本的梯度会被缩小。
                (loss / len(batch)).backward()
                loss_sum += loss.detach().item()
                seen.append(item.sample_id)
            if any(p.grad is None for p in params):
                raise RuntimeError("存在未参与反向传播的 LoRA 参数")
            norm = torch.nn.utils.clip_grad_norm_(
                params, cfg["max_grad_norm"], error_if_nonfinite=True
            )
            optimizer.step()
            step += 1
            metric = dict(
                step=step,
                epoch=math.ceil(step / steps_per_epoch),
                consumed=len(seen),
                batch=len(batch),
                loss=loss_sum / len(batch),
                lr=lr,
                grad_norm=float(norm),
                seconds=round(monotonic() - started, 3),
            )
            print(json.dumps(metric, allow_nan=False), file=log, flush=True)
            print(
                f"更新 {step}/{total} · 样本 {len(seen)} · loss {metric['loss']:.5f} · lr {lr:.3g}",
                flush=True,
            )
            if (
                step % steps_per_epoch == 0
                and Counter(seen[-len(examples) :]) != wanted
            ):
                raise RuntimeError("本轮样本覆盖不完整或出现重复")
            if step % cfg["save_steps"] == 0 or step == total:
                checkpoint(folder, model, optimizer, run_id, step, seen)
    # 检查权重已更新，再保存供推理使用的轻量适配器和原始分词器。
    if not all(torch.isfinite(p.detach()).all().item() for p in params):
        raise FloatingPointError("训练后的适配器包含非有限数")
    if not any(
        "lora_B" in n and p.detach().count_nonzero().item()
        for n, p in trainable.items()
    ):
        raise RuntimeError("适配器未更新")
    final = folder / "final"
    model.save_pretrained(final, safe_serialization=True, save_embedding_layers=False)
    tokenizer.save_pretrained(final)
    if not (final / "adapter_model.safetensors").is_file():
        raise RuntimeError("未能保存适配器")
    write_json(folder / "coverage.json", dict(consumed_ids=seen))
    summary = dict(
        run_id=run_id,
        steps=step,
        epochs=cfg["epochs"],
        samples_per_epoch=len(examples),
        consumed=len(seen),
        unique_samples=len(set(seen)),
        last_batch=len(schedule[-1]),
        stages=Counter(r.stage for r in examples),
        adapter_updated=True,
    )
    write_json(folder / "complete.json", summary)
    print("适配器已保存", final, flush=True)
    return summary
