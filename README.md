# Mosaic Decode

[中文版](README.zh.md)

Mosaic Decode is a Windows BF16 decoding engine for [MiniCPM5-1B-Xing4.1-Preview-dots3-note-prev-Opus-4.7-DeepSeek-V4.1-Flash-1017-SenseNova-6.8-Flash-SenseNova-6.8-Flash-Lite-Atria-Dawn-Distilled](https://huggingface.co/XiaoDev/MiniCPM5-1B-Xing4.1-Dots3-Opus4.7-DeepSeekV4.1-SenseNova6.8-Flash-and-Lite-AtriaDawn-Distilled).

Peak throughput reached **319.79 tok/s** on an RTX 4060 Laptop GPU.

![Peak throughput of 49.53 tok/s with Transformers and 319.79 tok/s with Mosaic Decode](asset/en/throughput.svg)

<p align="center">
  <sub>RTX 4060 Laptop GPU (8 GB) · Windows · BF16 decoding</sub><br>
  <sub>Base MiniCPM5-1B with Transformers (SDPA) vs. the fused model with Mosaic Decode (parallel tree verification).</sub><br>
  <sub>6.46× compares peak rates across different checkpoints and generation settings.</sub>
</p>

## Method

A lightweight two-layer draft head predicts upcoming tokens. The engine also looks up matching continuations in a table and the chat history. It groups candidates by shared prefix into a tree of up to 16 nodes, including the root.

![Committing R, B and E takes three autoregressive passes or one tree verification pass](asset/en/overview.svg)

The target model verifies the tree in one forward pass. The engine follows matching predictions and commits the accepted path. Here, B and E both match, so it commits **R → B → E** together.

![Candidate tree, tree attention mask and parallel predictions for each node](asset/en/verification.svg)

Tree attention isolates branches. Beyond the shared history, E sees only R, B and itself. Its prediction X falls outside the tree and becomes the next root.

## Inference optimizations

![Fused kernels, static KV cache, CUDA Graph replay and two-stage CUDA argmax](asset/en/optimizations.svg)

- **Fused kernels** combine RoPE and KV writes in one launch, avoiding an intermediate round trip to GPU memory. The engine also fuses residual addition with normalization and the elementwise operations in SwiGLU.
- **Static KV cache** keeps the shared prefix and packs R, B and E into consecutive slots, freeing the rest for reuse.
- **CUDA Graph replay** uses six length buckets. Contexts of 600 and 1,200 tokens both reuse the graph captured for 2,048 tokens.
- **Two-stage CUDA argmax** splits the 130,560-entry vocabulary into 128 blocks. Each block selects its highest-scoring token, then the second stage selects the winner among the 128 results. The figure shows three blocks for clarity.

## Quick start

Windows x64 · 64-bit Python 3.12 · BF16-capable NVIDIA GPU · CUDA 12.6-compatible driver

Run in PowerShell from the repository root.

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

For a local checkpoint, skip the first download command and set `$env:MOSAIC_MODEL_DIR = "D:\models\minicpm5-fused"` before launch. Still download the draft head and continuation table into `engine/assets/`.

| Command | Action |
| --- | --- |
| `/thinking` | Show reasoning from the previous turn |
| `/reset` | Clear the conversation and cached prefix |
| `/repeat-ok` | Allow repetition in the next answer |
| `/exit` | Exit chat |

The context limit is 32,768 tokens. Each turn allows up to 8,192 reasoning tokens and 2,048 answer tokens, plus the end-of-thinking marker.

## Citation

[XiaoDev · Distilled model](https://huggingface.co/XiaoDev/MiniCPM5-1B-Xing4.1-Dots3-Opus4.7-DeepSeekV4.1-SenseNova6.8-Flash-and-Lite-AtriaDawn-Distilled) · [OpenBMB · MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B)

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
