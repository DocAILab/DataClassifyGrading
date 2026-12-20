# DCG 服务器运行说明

包内有两个独立入口。训练只监督四个阶段的规划结果 `program`，无需启动推理服务。基线推理沿用原框架的模型服务配置，不会自动加载训练产出的 LoRA。

| 目录 | 内容 |
| --- | --- |
| `train/SFT/` | Planner 训练入口、配置、依赖和训练模块 |
| `train/SFT/data/SFT_data/clean/` | 1,000 个字段的 2,186 条训练样本及校验文件 |
| `notrain/` | 四阶段推理框架、69 个 Skill、提示词和配置 |
| `notrain/data/` | 422 条金融验证数据及分类分级标准。默认读取 `no_description/`，根目录提供同一验证集的全字段版本 |

## 解压与校验

将 `DCG_SFT.zip` 和同目录的 `DCG_SFT.zip.sha256` 上传到服务器，在 Linux Bash 中执行。若只上传了 ZIP，可跳过第一行，解压后仍可校验包内文件。

```bash
sha256sum -c DCG_SFT.zip.sha256
unzip -q DCG_SFT.zip
cd DCG_SFT
sha256sum --quiet -c SHA256SUMS
```

后续命令均在 `DCG_SFT/` 根目录执行。建议使用 Python 3.11 独立环境。可按需只安装其中一套依赖。

## 训练 Planner

正式训练需要支持 BF16 的 NVIDIA GPU。先在当前 Python 环境安装匹配服务器驱动的 CUDA 版 PyTorch，再安装训练依赖。以下检查应显示至少一张可见 GPU 且 BF16 可用。

```bash
python -m pip install -r train/SFT/requirements.txt
python -c 'import torch; print("GPU", torch.cuda.device_count(), "BF16", torch.cuda.is_available() and torch.cuda.is_bf16_supported())'
```

基座权重和分词器需另备。如果服务器上已有完整的 Qwen3.5-9B 目录，先把下一段的模型路径改成实际位置。第一条 Python 命令校验全量样本，第二条启动正式训练。

```bash
MODEL_DIR=/path/to/Qwen3.5-9B
python train/SFT/train.py --mode check --model "$MODEL_DIR"
python train/SFT/train.py --model "$MODEL_DIR"
```

允许访问 Hugging Face 的服务器可省略两条命令中的 `--model "$MODEL_DIR"`，程序会按 `train/SFT/config.yaml` 中固定的版本获取 `Qwen/Qwen3.5-9B`。如需先在 CPU 试跑，把 `--mode check` 改为 `--mode smoke`。试跑使用分词器和随机初始化的小模型，从四个阶段各取一条数据，输出单独存放。

默认训练 1 轮，梯度累积 16 条，共 137 次参数更新。可用 `CUDA_VISIBLE_DEVICES` 限定显卡。多卡由单个 Python 进程自动分片，请直接使用上面的 `python` 命令启动。

| 训练阶段 | 样本数 |
| --- | ---: |
| metadata_acquisition | 1,000 |
| semantic_interpretation | 507 |
| standard_alignment | 435 |
| evidence_reasoning | 244 |

`planner.jsonl` 保留清洗后的原始训练行。`index.jsonl` 和 `summary.json` 只保留加载器校验内容、工具顺序和数据分布所需的字段。两份验证集均不参与训练。

检查报告在 `train/SFT/outputs/training/check/data_audit.json`。正式训练成功后，在 `train/SFT/outputs/training/train/` 下查看 `complete.json` 和 `coverage.json`，其中 `final/` 保存 LoRA 适配器和分词器。

如果训练中断，保留原来的模型路径与配置，用最近的 `checkpoint-N` 续训。下例假设最新保存的是第 20 步。

```bash
python train/SFT/train.py --model "$MODEL_DIR" --resume train/SFT/outputs/training/train/checkpoint-20
```

## 运行未微调推理基线

仅在需要跑基线时执行。默认使用百炼的 `qwen3.5-plus`，会产生真实 API 调用和费用。密钥通过环境变量传入，训练无需该密钥。

```bash
python -m pip install -r notrain/requirements.txt
read -rs -p '请输入百炼 API Key ' DCG_API_KEY
echo
export DCG_API_KEY
python notrain/src/main.py --index 0
```

需要验证全部 422 条时，再执行 `python notrain/src/batch.py`。单条日志写入 `notrain/log/outputs/`，批量结果写入 `notrain/results/`。切换全字段版时，将 `notrain/config.yaml` 的 `data_dir` 改为 `data`。可通过 `DCG_BASE_URL` 和 `DCG_MODEL` 覆盖服务地址和模型名。
