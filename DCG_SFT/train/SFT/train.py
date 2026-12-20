"""Planner SFT 入口。默认用 data/SFT_data/clean 的全部监督样本训练 Qwen3.5-9B 语言层 LoRA。"""

import argparse
import math
import os
from pathlib import Path

import yaml
from training.data import digest, prepare

HERE = Path(__file__).resolve().parent


def arguments(argv=None):
    """默认读取入口同目录的 config.yaml。支持只检查数据、CPU 冒烟测试和正式训练。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=HERE / "config.yaml")
    p.add_argument(
        "--mode",
        choices=["train", "check", "smoke"],
        default="train",
        help="train 全量训练，check 全量分词检查，smoke 随机小模型试跑",
    )
    p.add_argument("--model", help="本地 Qwen3.5-9B 权重目录，检查或试跑时只需分词器")
    p.add_argument("--data-dir", type=Path, help="含 clean 子目录的 SFT_data")
    p.add_argument("--output", type=Path, help="本次运行的独立目录，默认按模式分开")
    p.add_argument("--resume", type=Path, help="本机训练生成的 checkpoint-N 目录")
    return p.parse_args(argv)


def configuration(args):
    """用 YAML 文件定位默认数据与模型，命令行路径则以调用时的工作目录为准。"""
    base = args.config.resolve().parent
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
    data_dir = base / cfg.pop("data_dir")
    root = args.data_dir or data_dir
    default_dir = base / cfg.pop("output_dir") / args.mode
    if args.model:
        cfg["model"] = str(Path(args.model).resolve())
        if not Path(cfg["model"]).is_dir():
            raise ValueError("--model 需要指向本地权重或分词器目录")
    elif (base / cfg["model"]).is_dir():
        cfg["model"] = str((base / cfg["model"]).resolve())
    for key in ("epochs", "max_length", "gradient_accumulation_steps", "save_steps"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} 必须是正整数")
    if (
        cfg["learning_rate"] <= 0
        or cfg["warmup_steps"] < 0
        or cfg["max_grad_norm"] <= 0
    ):
        raise ValueError("请检查学习率、预热和梯度裁剪配置")
    if args.resume:
        if args.mode == "check" or args.output:
            raise ValueError("续训时仅使用 --resume 指定原运行的断点目录")
        folder = args.resume.resolve().parent
        if not (args.resume / "training_state.pt").is_file():
            raise ValueError("本地断点缺少 training_state.pt")
    else:
        folder = (args.output or default_dir).resolve()
    if args.mode == "smoke":
        # 四阶段各用一条真实记录做 CPU 前反向和保存测试，绝不加载正式 9B 权重。
        cfg.update(
            epochs=1, gradient_accumulation_steps=3, warmup_steps=0, save_steps=1
        )
    return cfg, Path(root).resolve(), folder


def main(argv=None):
    """先审计所有样本，再进入训练；训练结果、试跑与数据检查写入不同目录。"""
    args = arguments(argv)
    cfg, root, folder = configuration(args)
    import torch

    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("本入口采用单进程模型分片，请用 python train.py 启动")
    if args.mode == "train" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(
            "正式配置需要支持 BF16 的 CUDA 训练环境。CPU 可用 --mode check 或 --mode smoke"
        )
    if (
        args.mode != "check"
        and not args.resume
        and folder.exists()
        and any(folder.iterdir())
    ):
        raise FileExistsError(
            f"训练目录已存在，请指定新的 --output 或用 --resume 续训。{folder}"
        )
    if args.resume and (
        (folder / "complete.json").exists()
        or max(int(p.name.split("-")[-1]) for p in folder.glob("checkpoint-[0-9]*"))
        != int(args.resume.name.split("-")[-1])
    ):
        raise ValueError("请使用尚未完成的实验的最新断点，避免覆盖后续结果")
    from transformers import AutoTokenizer, set_seed
    from training.model import load_model, source
    from training.loop import fit, write_json

    set_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], **source(cfg))
    print(f"加载 {root / 'clean' / 'planner.jsonl'}", flush=True)
    examples, report = prepare(
        root, tokenizer, min(cfg["max_length"], tokenizer.model_max_length)
    )
    report["data_dir"] = str(root)
    print(
        f"字段 {report['fields']}，样本 {len(examples)}，最长 {report['max_tokens']} tokens，监督 {report['supervised_tokens']:,} tokens",
        flush=True,
    )
    print("分阶段数量", report["stages"], flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    if args.mode == "check":
        report["updates_per_epoch"] = math.ceil(
            len(examples) / cfg["gradient_accumulation_steps"]
        )
        write_json(folder / "data_audit.json", report)
        return
    smoke = args.mode == "smoke"
    if smoke:
        torch.set_num_threads(min(4, torch.get_num_threads()))
        examples = [
            max((x for x in examples if x.stage == s), key=lambda x: len(x.tokens))
            for s in report["stages"]
        ]
        print("CPU 冒烟测试，仅验证训练代码，不生成可用于推理的正式权重", flush=True)
    # 数据和超参数共同界定恢复边界，任何被替换的训练行都会改变指纹。
    run_id = digest([args.mode, cfg, report["sha256"], report["token_sha256"]])
    manifest = dict(
        mode=args.mode,
        config=cfg,
        run_id=run_id,
        training_rows=len(examples),
        audit=report,
    )
    if args.resume:
        import json

        if (
            json.loads((folder / "manifest.json").read_text(encoding="utf8"))["run_id"]
            != run_id
        ):
            raise ValueError("数据、配置或训练模式不同，不能从该断点恢复")
    else:
        write_json(folder / "manifest.json", manifest)
    model, params = load_model(cfg, smoke)
    fit(model, params, examples, tokenizer, cfg, folder, run_id, args.resume)


if __name__ == "__main__":
    main()
