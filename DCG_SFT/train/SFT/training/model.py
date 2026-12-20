"""为 Qwen3.5 语言层装载 LoRA。真实训练加载学生权重，本机验证只用显式指定的小型随机模型。"""

import torch
from torch.nn import functional as F


def source(cfg):
    """本地模型目录不传远端版本号，Hub 模型固定到配置中指定的版本。"""
    from pathlib import Path

    if Path(cfg["model"]).is_dir():
        return {"local_files_only": True}
    return {"revision": cfg["revision"]}


def tiny_model():
    """缩小 Qwen3.5 的隐藏层和层数，保留真实词表、两种注意力投影和多模态结构用于 CPU 试跑。"""
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    text = dict(
        vocab_size=248320,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=1,
        linear_num_value_heads=1,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        rope_parameters=dict(
            rope_type="default",
            rope_theta=10000000,
            partial_rotary_factor=0.5,
            mrope_section=[2, 1, 1],
            mrope_interleaved=True,
        ),
    )
    vision = dict(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        out_hidden_size=32,
        num_position_embeddings=64,
        deepstack_visual_indexes=[],
    )
    cfg = Qwen3_5Config(text_config=text, vision_config=vision)
    cfg._attn_implementation = "sdpa"
    return Qwen3_5ForConditionalGeneration(cfg)


def load_model(cfg, smoke):
    """正式模式使用单进程 BF16，单卡直接放置，多卡将一个模型分片，避免重复训练数据。"""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText

    if smoke:
        base = tiny_model()
    else:
        base = AutoModelForImageTextToText.from_pretrained(
            cfg["model"],
            **source(cfg),
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="balanced" if torch.cuda.device_count() > 1 else {"": 0},
        )
        if any(p.device.type != "cuda" for p in base.parameters()):
            raise RuntimeError("模型未能完整放入可见 GPU，请使用更多显存或增加可见显卡")
    base.config.use_cache = False
    base.config.text_config.use_cache = False
    # 只枚举语言解码层，避免给同名视觉投影装载可训练参数。
    lora = cfg["lora"]
    wanted = set(lora["target_modules"])
    targets = [
        name
        for name, layer in base.named_modules()
        if name.startswith("model.language_model.layers.")
        and name.rsplit(".", 1)[-1] in wanted
        and isinstance(layer, torch.nn.Linear)
    ]
    missing = wanted - {n.rsplit(".", 1)[-1] for n in targets}
    if not targets or missing:
        raise ValueError(f"请检查 Qwen3.5 语言层 LoRA 投影 {sorted(missing or wanted)}")
    if cfg["gradient_checkpointing"]:
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        base.enable_input_require_grads()
    model = get_peft_model(
        base,
        LoraConfig(
            r=lora["rank"],
            lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"],
            target_modules=targets,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if not trainable or any(
        ".lora_" not in n or ".language_model.layers." not in n for n in trainable
    ):
        raise RuntimeError("存在非语言层 LoRA 的可训练参数，终止训练")
    print(
        f"LoRA 目标层 {len(targets)}，可训练参数 {sum(p.numel() for p in trainable.values()):,}",
        flush=True,
    )
    model.train()
    return model, trainable


def answer_loss(logits, target):
    """自回归右移一位，只让答案和 EOS 参与交叉熵；末尾 EOS 的下一步预测不计入损失。"""
    if logits.shape[1] != target.shape[1] + 1:
        raise ValueError("模型没有正确返回目标区间的 logits")
    return F.cross_entropy(
        logits[:, :-1, :].float().reshape(-1, logits.shape[-1]),
        target.to(logits.device).reshape(-1),
    )


def loss_for(model, item):
    """单条完整输入无需补齐。保留全部注意力上下文，仅对最后的目标区间做词表投影。"""
    device = model.get_input_embeddings().weight.device
    ids = torch.tensor([item.tokens], dtype=torch.long, device=device)
    result = model(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=False,
        logits_to_keep=item.target_size + 1,
    )
    return answer_loss(result.logits, ids[:, item.start :])
