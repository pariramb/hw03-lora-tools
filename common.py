"""Общий код для train.py и predict.py: формат промпта, разбор ответа, загрузка модели."""
import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"

SYSTEM = (
    "You translate a user query into function calls. You are given a list of available functions.\n"
    "Reply with a JSON list only, without any explanation: "
    '[{"name": "<function name>", "arguments": {"<parameter>": <value>}}]\n'
    "Use one list item per call. Only use functions from the list, and keep the parameter types "
    "from the descriptions.\n"
    "If none of the functions can answer the query, reply with an empty list: []"
)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def user_text(row):
    tools = json.dumps(row["tools"], ensure_ascii=False)
    return f"Available functions:\n{tools}\n\nQuery: {row['query']}"


def answer_text(row):
    return json.dumps(row["answers"], ensure_ascii=False)


def build_prompt(tokenizer, row, shots=()):
    """Готовая строка промпта. shots: примеры с answers, они идут как предыдущие реплики."""
    messages = [{"role": "system", "content": SYSTEM}]
    for s in shots:
        messages.append({"role": "user", "content": user_text(s)})
        messages.append({"role": "assistant", "content": answer_text(s)})
    messages.append({"role": "user", "content": user_text(row)})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def parse_calls(text):
    """Текст модели -> список вызовов или None, если это не JSON нужного вида."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S)
    if fenced:
        text = fenced.group(1)
    try:
        calls = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return None
    if isinstance(calls, dict):
        calls = [calls]
    if not isinstance(calls, list):
        return None
    out = []
    for c in calls:
        if not isinstance(c, dict) or not isinstance(c.get("name"), str):
            return None
        args = c.get("arguments", {})
        if not isinstance(args, dict):
            return None
        out.append({"name": c["name"], "arguments": args})
    return out


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_tokenizer():
    return AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)


def load_base(device, quantize=False):
    """Веса в float32, как в эталоне курса; quantize=True загружает их в 4 битах (nf4)."""
    kwargs = {"dtype": torch.float32, "revision": BASE_REVISION}
    if quantize:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float32,
        )
        kwargs["device_map"] = {"": device}
        return AutoModelForCausalLM.from_pretrained(BASE_MODEL, **kwargs)
    return AutoModelForCausalLM.from_pretrained(BASE_MODEL, **kwargs).to(device)
