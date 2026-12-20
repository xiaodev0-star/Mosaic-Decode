"""Pinned fused checkpoint, optionally supplied from a local model directory."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FUSED = Path(
    os.environ.get("MOSAIC_MODEL_DIR", os.environ.get("MINICPM5_MODEL_DIR", ROOT / "model"))
).resolve()
FILES = ("config.json", "generation_config.json", "tokenizer.json",
         "tokenizer_config.json", "chat_template.jinja", "model.safetensors")


def require_files():
    missing = [name for name in FILES if not (FUSED / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{FUSED} missing {missing}. Download the model files listed in README.md "
            "or set MOSAIC_MODEL_DIR to the directory containing them."
        )


def load_model(directory=FUSED):
    import torch
    from transformers import AutoModelForCausalLM
    require_files()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required")
    model = AutoModelForCausalLM.from_pretrained(
        directory, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16)
    return model.cuda().requires_grad_(False).eval()
