"""Mosaic Decode command-line chat for the XiaoDev fused model."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import sys

from .model import ROOT, FUSED, load_model

TRANSFORMERS_VERSION = "5.6.2"
THINKING_BUDGET = 8192
ANSWER_BUDGET = 2048
CONTEXT_LENGTH = 32768
PREFILL_CHUNK_SIZE = 512
SYSTEM_PROMPT = (
    "你在离线对话中回答。按用户指定的语言和格式作答。"
    "简单问题简答，复杂问题分步求解并复核。"
    "缺少关键信息时，直接问用户一个具体问题。不确定时说明原因。"
)


class CudaChatDecoder:
    cache_bucket = 4096

    def __init__(self, model, thinking_budget, answer_budget, thinking_suffix, eos):
        from .native_tree import WIDTH, prepare_model

        prepare_model(model)
        self.lookup_tokens = WIDTH - 1
        self.model = model
        self.thinking_budget = thinking_budget
        self.thinking_suffix = thinking_suffix
        self.budget = thinking_budget + answer_budget + len(thinking_suffix)
        self.eos = eos
        self.verifier = None

    def generate(self, ids, on_tokens, stop_answer_loop=True):
        import torch

        with torch.inference_mode():
            return self._generate(ids, on_tokens, stop_answer_loop)

    def _generate(self, ids, on_tokens, stop_answer_loop):
        from .generate import graph_lookup_greedy
        from .native_tree import NativeTree

        ids = ids.to(self.model.device)
        needed = ids.size(1) + self.budget + self.lookup_tokens
        if self.verifier is None or needed > self.verifier.key_positions.numel():
            self.verifier = None
            capacity = ((needed + self.cache_bucket - 1) // self.cache_bucket) * self.cache_bucket
            self.verifier = NativeTree(self.model, ids, self.budget, capacity=capacity,
                                       prefill_chunk_size=PREFILL_CHUNK_SIZE)
            prefilled = True
        else:
            prefilled = False
        return graph_lookup_greedy(self.model, ids, self.budget, self.lookup_tokens, eos=self.eos,
                                   verifier=self.verifier, prefilled=prefilled, on_tokens=on_tokens,
                                   thinking_budget=self.thinking_budget, thinking_suffix=self.thinking_suffix,
                                   stop_thinking_loop=True, stop_answer_loop=stop_answer_loop)


def terminal_can_fold():
    if not sys.stdout.isatty():
        return False
    if sys.platform != "win32":
        return True
    import ctypes
    from ctypes import wintypes

    console = ctypes.windll.kernel32
    console.GetStdHandle.restype = wintypes.HANDLE
    handle = console.GetStdHandle(-11)
    mode = wintypes.DWORD()
    return bool(console.GetConsoleMode(handle, ctypes.byref(mode))
                and console.SetConsoleMode(handle, mode.value | 4))


def visible_text(text):
    return "".join(char for char in text if char.isprintable() or char in "\n\t")


class ReplyDisplay:
    def __init__(self, tokenizer, think_end, eos, show_thinking, folding):
        from tokenizers.decoders import DecodeStream

        self.make_stream = DecodeStream
        self.tokenizer = tokenizer.backend_tokenizer
        self.think_end = think_end
        self.eos = eos
        self.show_thinking = show_thinking
        self.folding = folding
        self.in_thinking = True
        self.alternate_screen = False
        self.started = False
        self.stream = DecodeStream(skip_special_tokens=True)
        print("模型正在生成 …", flush=True)

    def __call__(self, tokens):
        pending = []
        for token in tokens:
            if token == self.think_end and self.in_thinking:
                self.write(pending)
                pending.clear()
                self.close_thinking()
                self.in_thinking = False
                self.started = False
                self.stream = self.make_stream(skip_special_tokens=True)
            elif token not in self.eos:
                pending.append(token)
        self.write(pending)

    def write(self, tokens):
        if not tokens or (self.in_thinking and not self.show_thinking):
            return
        text = visible_text(self.stream.step(self.tokenizer, tokens) or "")
        if not self.started:
            text = text.lstrip()
            if not text:
                return
            if self.in_thinking and self.folding:
                print("\x1b[?1049h\x1b[H", end="", flush=True)
                self.alternate_screen = True
            print("思考> " if self.in_thinking else "模型> ", end="", flush=True)
            self.started = True
        print(text, end="", flush=True)

    def close_thinking(self):
        if self.alternate_screen:
            print("\x1b[?1049l", end="", flush=True)
            self.alternate_screen = False
            print("思考已折叠。输入 /thinking 展开。", flush=True)
        elif self.started:
            print(flush=True)

    def finish(self):
        if self.in_thinking:
            self.close_thinking()
        elif self.started:
            print(flush=True)


def split_reply(tokenizer, tokens, think_end, eos):
    complete = bool(tokens and tokens[-1] in eos)
    if complete:
        tokens = tokens[:-1]
    if think_end not in tokens:
        thinking = tokenizer.decode(tokens, skip_special_tokens=True).strip()
        return thinking, "", complete
    close = tokens.index(think_end)
    thinking = tokenizer.decode(tokens[:close], skip_special_tokens=True).strip()
    answer = tokenizer.decode(tokens[close + 1:], skip_special_tokens=True).strip()
    return thinking, answer, complete


def chat():
    from transformers import AutoTokenizer


    from .model import require_files
    require_files()
    tokenizer = AutoTokenizer.from_pretrained(FUSED, local_files_only=True)
    think_end = tokenizer.convert_tokens_to_ids("</think>")
    thinking_suffix = tokenizer.encode("</think>\n\n", add_special_tokens=False)
    if not thinking_suffix or thinking_suffix[0] != think_end:
        raise ValueError("模型缺少独立的思考结束 token")
    print(f"正在加载 {FUSED.name} …", flush=True)
    model = load_model(FUSED)
    if CONTEXT_LENGTH > model.config.max_position_embeddings:
        raise ValueError("上下文上限超过模型支持的最大位置数")
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())
    decoder = CudaChatDecoder(model, THINKING_BUDGET, ANSWER_BUDGET, thinking_suffix, eos)
    print("BF16 原生树验证已启用。", flush=True)
    system = {"role": "system", "content": SYSTEM_PROMPT}
    history = []
    last_thinking = ""
    stop_answer_loop = True
    folding = terminal_can_fold()
    print("输入消息开始对话。/thinking 查看上一轮思考，/reset 清空对话，/exit 退出。")

    while True:
        try:
            user = input("\n你> ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return
        if not user:
            continue
        if user == "/exit":
            return
        if user == "/reset":
            history.clear()
            if decoder.verifier is not None:
                decoder.verifier.prefilled_length = 0
            last_thinking = ""
            stop_answer_loop = True
            print("已清空对话。")
            continue
        if user == "/thinking":
            print(visible_text(last_thinking) if last_thinking else "暂无思考记录。")
            continue
        if user == "/repeat-ok":
            stop_answer_loop = False
            print("下一轮允许回答重复。")
            continue
        turn = {"role": "user", "content": user}
        prompt = tokenizer.apply_chat_template(
            [system, *history, turn], add_generation_prompt=True, enable_thinking=True, tokenize=False,
        )
        ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
        if ids.size(1) + decoder.budget > CONTEXT_LENGTH:
            print("这轮对话历史和输出预算超过了上下文上限。可用 /reset 开始新对话。")
            continue
        display = ReplyDisplay(tokenizer, think_end, eos, True, folding)
        try:
            tokens, stats = decoder.generate(ids, display, stop_answer_loop)
        except KeyboardInterrupt:
            return
        finally:
            display.finish()
        thinking, answer, complete = split_reply(tokenizer, tokens, think_end, eos)
        stop_answer_loop = True
        last_thinking = thinking
        history.extend((turn, {"role": "assistant", "content": answer, "reasoning_content": thinking}))
        if not answer:
            print("模型尚未输出最终回答。")
        if stats["forced_thinking_end"] == "budget":
            print(f"本轮思考达到 {THINKING_BUDGET} token 上限，已切换到回答。")
        elif stats["forced_thinking_end"] == "repetition":
            print("检测到思考反复重复，已切换到回答。")
        if stats.get("stopped_answer_loop"):
            print("检测到回答反复重复，已结束本轮。")
        elif not complete:
            print(f"本轮已用完 {ANSWER_BUDGET} token 的回答预算。")


def main():
    if (sys.stdout.encoding or "").lower().replace("-", "") != "utf8" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        installed = version("transformers")
    except PackageNotFoundError:
        installed = "未安装"
    if installed != TRANSFORMERS_VERSION:
        parser.error(f"当前解释器 {sys.executable} 的 Transformers 版本为 {installed}。"
                     f"此模型和 CUDA 推理入口需要项目锁定的 Transformers {TRANSFORMERS_VERSION}。"
                     f"请使用项目推理环境，或在独立环境中按 {ROOT / 'requirements.txt'} 安装依赖。")
    chat()
