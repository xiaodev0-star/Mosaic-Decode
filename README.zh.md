# Mosaic Decode

[English](README.md)

Mosaic Decode 是为 [MiniCPM5-1B-Xing4.1-Preview-dots3-note-prev-Opus-4.7-DeepSeek-V4.1-Flash-1017-SenseNova-6.8-Flash-SenseNova-6.8-Flash-Lite-Atria-Dawn-Distilled](https://huggingface.co/XiaoDev/MiniCPM5-1B-Xing4.1-Dots3-Opus4.7-DeepSeekV4.1-SenseNova6.8-Flash-and-Lite-AtriaDawn-Distilled) 开发的 Windows BF16 解码引擎。

在 RTX 4060 Laptop GPU 上实测峰值 **319.79 tok/s**。

![峰值吞吐量对比，Transformers 49.53 tok/s，Mosaic Decode 319.79 tok/s](asset/zh/throughput.svg)

<p align="center">
  <sub>RTX 4060 Laptop GPU（8 GB） · Windows · BF16 解码</sub><br>
  <sub>原版 MiniCPM5-1B 使用 Transformers（SDPA），融合模型使用 Mosaic Decode（树并行验证）。</sub><br>
  <sub>6.46× 为不同权重和生成条件下的实测峰值之比。</sub>
</p>

## 方法

双层轻量草稿头预测后续 token。引擎同时检索续写表和对话历史，找出其他可能的续写。共享前缀的候选合并成树，连同根节点最多 16 个节点。

![提交 R、B、E，自回归解码需三次前向，树并行解码只需一次](asset/zh/overview.svg)

主模型一次前向验证整棵树，沿预测匹配的路径提交 token。图中连续命中 B 和 E，一次提交 **R → B → E**。

![候选树、树注意力掩码与各节点的并行预测](asset/zh/verification.svg)

树注意力隔离不同分支。除共享历史外，E 只能看到 R、B 和自身。E 预测的 X 不在树中，成为下一轮的根节点。

## 推理优化

![融合内核、静态 KV 缓存、CUDA Graph 复用与两阶段 CUDA argmax](asset/zh/optimizations.svg)

- **融合内核**将 RoPE 和 KV 写入合为一次内核调用，省去中间结果的显存读写。残差加法与归一化、SwiGLU 也使用融合内核。
- **静态 KV 缓存**保留共享前缀，将 R、B、E 的 KV 连续存放，腾出的槽位供下一轮复用。
- **CUDA Graph** 按长度分六档。图中 600 和 1,200 个 token 都使用 2,048 档的计算图。
- **两阶段 CUDA argmax** 将 130,560 个词表项分为 128 块。每块选出最高分 token，再从 128 个结果中选出全局最高分。图中仅示意三块。

## 快速开始

Windows x64 · 64 位 Python 3.12 · 支持 BF16 的 NVIDIA GPU · 兼容 CUDA 12.6 的驱动

在仓库根目录运行 PowerShell 命令。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

$repo = "XiaoDev/MiniCPM5-1B-Xing4.1-Dots3-Opus4.7-DeepSeekV4.1-SenseNova6.8-Flash-and-Lite-AtriaDawn-Distilled"
$rev = "5f86705b8e39c84032b178e6cc2967e0524789ae"
.\.venv\Scripts\hf.exe download $repo `
    model.safetensors config.json generation_config.json `
    tokenizer.json tokenizer_config.json chat_template.jinja `
    --revision $rev --local-dir .\model

.\.venv\Scripts\hf.exe download $repo `
    Draft/multi-layer640-bf16.safetensors Draft/continuations.npy `
    --revision $rev --local-dir .\model
New-Item -ItemType Directory -Force .\engine\assets | Out-Null
Copy-Item .\model\Draft\multi-layer640-bf16.safetensors, .\model\Draft\continuations.npy .\engine\assets\

.\.venv\Scripts\python.exe infer.py
```

已有主模型时可跳过第一条下载命令，启动前设置 `$env:MOSAIC_MODEL_DIR = "D:\models\minicpm5-fused"`。仍需下载草稿头和续写表，放入 `engine/assets/`。

| 对话命令 | 功能 |
| --- | --- |
| `/thinking` | 查看上一轮思考内容 |
| `/reset` | 清空对话和已缓存的前缀 |
| `/repeat-ok` | 允许下一轮回答重复 |
| `/exit` | 退出对话 |

上下文上限 32,768 token。每轮最多 8,192 个思考 token、2,048 个回答 token，另预留思考结束标记。

## 引用

[XiaoDev · 融合模型](https://huggingface.co/XiaoDev/MiniCPM5-1B-Xing4.1-Dots3-Opus4.7-DeepSeekV4.1-SenseNova6.8-Flash-and-Lite-AtriaDawn-Distilled) · [OpenBMB · MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B)

```bibtex
@misc{minicpm5distilled,
  title  = {MiniCPM5-1B-Xing4.1-Preview-dots3-note-prev-Opus-4.7-DeepSeek-V4.1-Flash-1017-SenseNova-6.8-Flash-SenseNova-6.8-Flash-Lite-Atria-Dawn-Distilled},
  year   = {2026},
  note   = {Offline distillation, 88/12 weight fusion; MMLU-ProX-Lite zh 179/588 (30.44\%)},
  url    = {https://huggingface.co/XiaoDev/MiniCPM5-1B-Xing4.1-Dots3-Opus4.7-DeepSeekV4.1-SenseNova6.8-Flash-and-Lite-AtriaDawn-Distilled}
}

@misc{minicpm5,
  title  = {MiniCPM5-1B},
  author = {OpenBMB},
  year   = {2026},
  url    = {https://huggingface.co/openbmb/MiniCPM5-1B}
}
```
